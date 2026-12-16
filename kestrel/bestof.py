"""Hardware-free helpers for likelihood best-of-n and selective answering.

Majority voting failed on S1 (sampled errors are correlated). This module
implements two different inference-time signals over the same k samples:
mean-logprob ranking (pick the most probable completion) and agreement-based
selective answering (abstain when samples disagree too much), scored as an
accuracy-vs-coverage curve against the frozen extractor.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from kestrel.paired_eval import paired_bootstrap_ci, paired_se_pp, summarize_arm

BESTOF_ARMS = ("greedy", "bestof")


def mean_logprob(token_logprobs: list[float]) -> float:
    """Mean per-token logprob of a completion (higher is more probable)."""
    if not token_logprobs:
        return float("-inf")
    return mean(token_logprobs)


def best_sample_index(samples: list[tuple[str, list[float]]]) -> int:
    """Index of the sample with the highest mean logprob (ties keep first)."""
    if not samples:
        raise ValueError("no samples to rank")
    scores = [mean_logprob(lps) for _, lps in samples]
    return max(range(len(scores)), key=lambda i: scores[i])


def agreement_rate(extracted: list[str]) -> float:
    """Fraction of samples agreeing with the modal extracted answer."""
    if not extracted:
        return 0.0
    from kestrel.overlay import modal_answer

    winner = modal_answer(extracted)
    return sum(1 for a in extracted if a == winner) / len(extracted)


def selective_curve(
    rows: list[dict[str, Any]], coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
) -> list[dict[str, Any]]:
    """Accuracy at fixed coverage when abstaining on lowest-agreement items.

    Each row: {correct: bool, agreement: float}. Items are ranked by
    agreement descending (ties keep input order); the top ``coverage``
    fraction are answered, the rest abstained.
    """
    ordered = sorted(
        enumerate(rows), key=lambda pair: (-float(pair[1]["agreement"]), pair[0])
    )
    curve: list[dict[str, Any]] = []
    total = len(ordered)
    for cov in coverages:
        keep = max(1, int(round(cov * total))) if total else 0
        kept = [row for _, row in ordered[:keep]]
        correct = sum(1 for row in kept if row["correct"])
        curve.append(
            {
                "coverage": cov,
                "answered": keep,
                "accuracy_pct": round(correct / keep * 100, 2) if keep else 0.0,
            }
        )
    return curve


def bestof_verdict(
    *, delta_pp: float, ci_pp: list[float], energy_ratio_value: float | None
) -> dict[str, Any]:
    """Demo-lift rule for likelihood best-of-n vs greedy (same bar as overlay)."""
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


def paired_vs_greedy(
    records: list[dict[str, Any]], arm: str = "bestof", *, seed: int = 20260102
) -> dict[str, Any]:
    """Best-of arm correctness minus greedy, paired, with CI/MDE."""
    greedy = {r["item_id"]: r for r in records if r["arm"] == "greedy"}
    diffs = []
    for rec in records:
        if rec["arm"] != arm:
            continue
        base = greedy.get(rec["item_id"])
        if base is not None:
            diffs.append(float(rec["correct"]) - float(base["correct"]))
    if not diffs:
        raise ValueError("no paired best-of records")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    se = paired_se_pp(diffs)
    return {
        "delta_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "ci_pp": list(ci),
        "standard_error_pp": se,
        "mde_80pct_pp": round(2.8 * se, 2),
        "pairs": len(diffs),
    }


def arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: summarize_arm([r for r in records if r["arm"] == name])
        for name in BESTOF_ARMS
    }
