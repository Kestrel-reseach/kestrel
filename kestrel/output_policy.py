"""Hardware-free helpers for the output-policy (brevity) paired screen.

Arms 0 and 2 are the frozen incumbent prompt, bracketing arm 1, which keeps the
same weights and item text but asks for a short canonical answer and stops at
the first line. All helpers are pure Python.
"""

from __future__ import annotations

import random
from typing import Any

from kestrel.paired_eval import paired_bootstrap_ci, paired_se_pp, summarize_arm

POLICY_ARMS = ("baseline_a", "brevity", "baseline_b")
BREVITY_SUFFIX = (
    " Answer as briefly as possible: give only the final answer, with no "
    "explanation and no extra sentences."
)
MCQ_GROUPS = ("science_mcq", "knowledge_mcq")
# Caps for the brevity arm per group. Code and math keep their frozen caps so a
# short answer can never truncate a program or a worked solution.
BREVITY_CAPS: dict[str, int] = {
    "math": 512,
    "science_mcq": 8,
    "knowledge_mcq": 8,
    "code": 1024,
    "knowledge_qa": 48,
    "memory_probe": 48,
}
# Groups where a newline ends a complete answer, so the brevity arm may stop.
FIRST_LINE_GROUPS = ("science_mcq", "knowledge_mcq", "knowledge_qa", "memory_probe")


def interleave_policy_aba(n_items: int, seed: int) -> list[tuple[int, int]]:
    """Return (item_index, arm_index) in a seeded A/B/A order per item."""
    if n_items <= 0:
        return []
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    return [(item, arm) for item in order for arm in (0, 1, 2)]


def apply_brevity(system_prompt: str) -> str:
    """Append the frozen brevity instruction to a system prompt."""
    return f"{system_prompt.rstrip()}{BREVITY_SUFFIX}"


def policy_cap(group: str, base_cap: int, *, brevity: bool) -> int:
    """Return the completion cap for a group under a policy."""
    if not brevity:
        return base_cap
    return min(base_cap, BREVITY_CAPS.get(group, base_cap))


def policy_stop(group: str, *, brevity: bool) -> list[str] | None:
    """Return stop sequences for a group under a policy."""
    if not brevity:
        return ["\n"] if group in MCQ_GROUPS else None
    return ["\n"] if group in FIRST_LINE_GROUPS else None


def joules_per_correct(records: list[dict[str, Any]], arm: str) -> float | None:
    """Net joules per correct answer for one arm."""
    rows = [rec for rec in records if rec["arm"] == arm]
    correct = sum(1 for rec in rows if rec["correct"])
    if not rows or correct == 0:
        return None
    return sum(float(rec["net_energy_joules"]) for rec in rows) / correct


def energy_ratio(records: list[dict[str, Any]]) -> float | None:
    """Brevity J/correct divided by bracketing baseline J/correct (mean of A1/A2)."""
    brevity = joules_per_correct(records, "brevity")
    a1 = joules_per_correct(records, "baseline_a")
    a2 = joules_per_correct(records, "baseline_b")
    if brevity is None or a1 is None or a2 is None:
        return None
    baseline = (a1 + a2) / 2.0
    return round(brevity / baseline, 4) if baseline else None


def paired_vs_baseline(
    records: list[dict[str, Any]], *, seed: int = 20260102
) -> dict[str, Any]:
    """Brevity correctness minus the A1 baseline, with paired CI and MDE."""
    by_key = {
        (rec["item_id"], rec["arm"]): rec
        for rec in records
        if rec["arm"] in POLICY_ARMS
    }
    diffs = []
    for candidate in records:
        if candidate["arm"] != "brevity":
            continue
        key = (candidate["item_id"], "baseline_a")
        if key in by_key:
            diffs.append(float(candidate["correct"]) - float(by_key[key]["correct"]))
    if not diffs:
        raise ValueError("no paired brevity/baseline records")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    se = paired_se_pp(diffs)
    return {
        "delta_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "ci_pp": list(ci),
        "standard_error_pp": se,
        "mde_80pct_pp": round(2.8 * se, 2),
        "pairs": len(diffs),
    }


def drift_check(
    records: list[dict[str, Any]], *, seed: int = 20260102
) -> dict[str, Any]:
    """A1 vs A2 drift; a large value signals session instability."""
    a1 = {rec["item_id"]: rec for rec in records if rec["arm"] == "baseline_a"}
    a2 = {rec["item_id"]: rec for rec in records if rec["arm"] == "baseline_b"}
    diffs = [
        float(a2[key]["correct"]) - float(a1[key]["correct"]) for key in a1 if key in a2
    ]
    if not diffs:
        raise ValueError("no paired A1/A2 records")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    return {"drift_pp": round(sum(diffs) / len(diffs) * 100, 2), "ci_pp": list(ci)}


def truncations_by_group(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Truncation counts per arm and group, so the cap can be audited."""
    out: dict[str, dict[str, int]] = {}
    for arm in POLICY_ARMS:
        rows = [rec for rec in records if rec["arm"] == arm]
        by_group: dict[str, int] = {}
        for rec in rows:
            group = str(rec["group"])
            by_group[group] = by_group.get(group, 0) + int(bool(rec.get("truncated")))
        out[arm] = by_group
    return out


def screen_verdict(
    *,
    delta_pp: float,
    ci_pp: list[float],
    energy_ratio_value: float | None,
    drift_pp: float,
    truncation_increase: int,
) -> dict[str, Any]:
    """Apply the pre-registered output-policy screen rule.

    Promising: accuracy within 3 pp of the baseline (paired CI lower bound no
    worse than -3 pp) and at most 0.50x baseline J/correct.
    Kill: accuracy at or below -3 pp, energy above 0.60x, any truncation
    increase over the frozen baseline, or session drift above 2 pp.
    """
    reasons: list[str] = []
    if drift_pp > 2.0:
        reasons.append(f"A1-A2 drift {drift_pp} pp exceeds 2 pp")
    if delta_pp <= -3.0:
        reasons.append(f"accuracy delta {delta_pp} pp at or below -3 pp")
    if energy_ratio_value is None or energy_ratio_value > 0.60:
        reasons.append(f"energy ratio {energy_ratio_value} above 0.60x")
    if truncation_increase > 0:
        reasons.append(f"{truncation_increase} more truncated outputs than baseline")
    if reasons:
        return {"verdict": "KILL", "reasons": reasons}
    if (
        ci_pp[0] >= -3.0
        and energy_ratio_value is not None
        and energy_ratio_value <= 0.50
    ):
        return {"verdict": "PROMISING", "reasons": []}
    return {
        "verdict": "INCONCLUSIVE",
        "reasons": ["accuracy held but energy ratio did not reach 0.50x"],
    }


def arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: summarize_arm([r for r in records if r["arm"] == name])
        for name in POLICY_ARMS
    }
