"""Hardware-free helpers for the inference-overlay (self-consistency) demo screen.

The overlay samples k completions per item, extracts each answer with the
frozen extractor, and answers with the modal extracted answer (first sample
achieving it). Code items fall back to the first sample because programs
rarely repeat exactly. Pure Python; the runner owns model calls.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

from kestrel.paired_eval import paired_bootstrap_ci, paired_se_pp, summarize_arm

OVERLAY_ARMS = ("greedy", "majority")
VOTING_GROUPS = ("math", "science_mcq", "knowledge_mcq")


def modal_answer(extracted: list[str]) -> str:
    """Return the most frequent extracted answer (ties keep first-seen order)."""
    if not extracted:
        raise ValueError("no extracted answers to vote on")
    counts = Counter(extracted)
    best = max(counts.values())
    for answer in extracted:
        if counts[answer] == best:
            return answer
    raise AssertionError("unreachable")  # pragma: no cover


def choose_sample(
    samples: list[str],
    item: dict[str, Any],
    extractor: Callable[[dict[str, Any], str], tuple[Any, bool]],
) -> tuple[str, str, bool]:
    """Pick the demo answer sample under the overlay rule for one item.

    Returns (chosen_completion, extracted_answer, is_correct_fn_applied).
    Voting groups vote on extracted answers; other groups take sample 0.
    """
    if not samples:
        raise ValueError("no samples to choose from")
    group = str(item.get("group", ""))
    if group not in VOTING_GROUPS:
        extracted, correct = extractor(item, samples[0])
        return samples[0], str(extracted), bool(correct)
    extracted_all = [str(extractor(item, text)[0]) for text in samples]
    winner = modal_answer(extracted_all)
    for text, extracted in zip(samples, extracted_all, strict=True):
        if extracted == winner:
            _, correct = extractor(item, text)
            return text, winner, bool(correct)
    raise AssertionError("unreachable")  # pragma: no cover


def paired_overlay(
    records: list[dict[str, Any]], *, seed: int = 20260102
) -> dict[str, Any]:
    """Majority-arm correctness minus greedy, paired, with CI/MDE."""
    greedy = {r["item_id"]: r for r in records if r["arm"] == "greedy"}
    diffs = []
    for rec in records:
        if rec["arm"] != "majority":
            continue
        base = greedy.get(rec["item_id"])
        if base is not None:
            diffs.append(float(rec["correct"]) - float(base["correct"]))
    if not diffs:
        raise ValueError("no paired overlay records")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    se = paired_se_pp(diffs)
    return {
        "delta_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "ci_pp": list(ci),
        "standard_error_pp": se,
        "mde_80pct_pp": round(2.8 * se, 2),
        "pairs": len(diffs),
    }


def overlay_verdict(
    *, delta_pp: float, ci_pp: list[float], energy_ratio_value: float | None
) -> dict[str, Any]:
    """Demo-lift rule: gain is real if >=+3pp with CI excluding zero.

    Energy is reported, not gated, for the demo overlay (inference-time
    compute is the explicit trade); a ratio above 5x is flagged as impractical.
    """
    if delta_pp >= 3.0 and ci_pp[0] > 0.0:
        verdict = "DEMO_LIFT"
        reasons: list[str] = []
    elif delta_pp <= 0.0:
        verdict = "NO_LIFT"
        reasons = [f"delta {delta_pp} pp at or below zero"]
    else:
        verdict = "INCONCLUSIVE"
        reasons = ["gain below +3 pp or CI includes zero"]
    if energy_ratio_value is not None and energy_ratio_value > 5.0:
        reasons.append(
            f"energy ratio {energy_ratio_value}x exceeds 5x practicality cap"
        )
        if verdict == "DEMO_LIFT":
            verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "reasons": reasons, "energy_ratio": energy_ratio_value}


def arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: summarize_arm([r for r in records if r["arm"] == name])
        for name in OVERLAY_ARMS
    }
