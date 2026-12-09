"""Hardware-free helpers for the Falcon-H1 A/B/A paired screen.

Arms 0 and 2 are the same incumbent runtime, bracketing arm 1 (candidate) so
session drift is visible. All helpers are pure Python.
"""

from __future__ import annotations

import random
from typing import Any

from kestrel.paired_eval import paired_bootstrap_ci, paired_se_pp, summarize_arm

ARM_NAMES = ("baseline_a", "candidate", "baseline_b")


def interleave_aba(n_items: int, seed: int) -> list[tuple[int, int]]:
    """Return (item_index, arm_index) in a seeded A/B/A order per item."""
    if n_items <= 0:
        return []
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    return [(item, arm) for item in order for arm in (0, 1, 2)]


def paired_vs_baseline(
    records: list[dict[str, Any]], *, seed: int = 20260102
) -> dict[str, Any]:
    """Candidate correctness minus both baseline arms, with paired CI and MDE."""
    by_key = {
        (rec["item_id"], rec["arm"]): rec for rec in records if rec["arm"] in ARM_NAMES
    }
    candidates = [rec for rec in records if rec["arm"] == ARM_NAMES[1]]
    diffs = []
    for candidate in candidates:
        key = (candidate["item_id"], ARM_NAMES[0])
        if key in by_key:
            diffs.append(float(candidate["correct"]) - float(by_key[key]["correct"]))
    if not diffs:
        raise ValueError("no paired candidate/baseline records")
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
    """A1 vs A2 drift; a large CI signals session instability."""
    a1 = {rec["item_id"]: rec for rec in records if rec["arm"] == ARM_NAMES[0]}
    a2 = {rec["item_id"]: rec for rec in records if rec["arm"] == ARM_NAMES[2]}
    diffs = [
        float(a2[key]["correct"]) - float(a1[key]["correct"]) for key in a1 if key in a2
    ]
    if not diffs:
        raise ValueError("no paired A1/A2 records")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    return {"drift_pp": round(sum(diffs) / len(diffs) * 100, 2), "ci_pp": list(ci)}


def arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: summarize_arm([r for r in records if r["arm"] == name])
        for name in ARM_NAMES
    }


def strip_leading_bos(prompt: str, bos_token: str | None) -> str:
    """Strip one leading BOS token so llama_cpp does not prepend a duplicate BOS."""
    if bos_token and prompt.startswith(bos_token):
        return prompt[len(bos_token) :]
    return prompt


def curve_prompt_token_cap(target_length: int, context_length: int) -> int:
    """Leave room for llama_cpp's BOS token and one completion token inside n_ctx."""
    if context_length <= 2:
        raise ValueError("context_length must exceed 2")
    return min(target_length, context_length - 2)
