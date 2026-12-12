"""Hardware-free helpers for the selector/top-1 paired screen.

The oracle diagnostic found the gold passage already inside BM25 top-3 for
every item, so the remaining question is selection precision: does showing
one passage (BM25 rank 1, or a cross-encoder's pick) beat showing three?
All helpers are pure Python.
"""

from __future__ import annotations

from typing import Any

from kestrel.paired_eval import paired_bootstrap_ci, paired_se_pp, summarize_arm

SELECTOR_ARMS = ("top3", "top1", "reranked", "oracle")


def context_prompt(question: str, docs: list[dict[str, Any]]) -> str:
    """Build the deployed context prompt for a chosen passage list.

    Mirrors ``BM25Retriever.augment_knowledge_qa_prompt`` formatting so every
    arm differs only in which passages are shown, not in prompt shape.
    """
    blocks = [
        f"[{doc.get('rank', idx + 1)}] {doc.get('title', '')}: {doc.get('text', '')}"
        for idx, doc in enumerate(docs)
    ]
    context = "\n\n".join(blocks)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def best_index(scores: list[float]) -> int:
    """Return the index of the highest selector score."""
    if not scores:
        raise ValueError("no scores to select from")
    return max(range(len(scores)), key=lambda idx: scores[idx])


def paired_vs_top3(
    records: list[dict[str, Any]], arm: str, *, seed: int = 20260102
) -> dict[str, Any]:
    """One arm's correctness minus the top-3 baseline, with paired CI and MDE."""
    by_key = {
        (rec["item_id"], rec["arm"]): rec
        for rec in records
        if rec["arm"] in SELECTOR_ARMS
    }
    diffs = []
    for candidate in records:
        if candidate["arm"] != arm:
            continue
        key = (candidate["item_id"], "top3")
        if key in by_key:
            diffs.append(float(candidate["correct"]) - float(by_key[key]["correct"]))
    if not diffs:
        raise ValueError(f"no paired records for arm {arm}")
    ci = paired_bootstrap_ci(diffs, seed=seed)
    se = paired_se_pp(diffs)
    return {
        "arm": arm,
        "delta_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "ci_pp": list(ci),
        "standard_error_pp": se,
        "mde_80pct_pp": round(2.8 * se, 2),
        "pairs": len(diffs),
    }


def joules_per_correct(records: list[dict[str, Any]], arm: str) -> float | None:
    """Net GPU joules per correct answer for one arm (selector CPU cost excluded)."""
    rows = [rec for rec in records if rec["arm"] == arm]
    correct = sum(1 for rec in rows if rec["correct"])
    if not rows or correct == 0:
        return None
    return sum(float(rec["net_energy_joules"]) for rec in rows) / correct


def energy_ratio_vs_top3(records: list[dict[str, Any]], arm: str) -> float | None:
    """Arm J/correct divided by top-3 J/correct."""
    candidate = joules_per_correct(records, arm)
    baseline = joules_per_correct(records, "top3")
    if candidate is None or baseline is None or not baseline:
        return None
    return round(candidate / baseline, 4)


def capture_fraction(records: list[dict[str, Any]], arm: str) -> float | None:
    """Share of the oracle's net accuracy gain over top-3 captured by an arm.

    Net gains are used, not gross flips, so oracle losses count against the
    ceiling. Returns None when the oracle gains nothing over top-3.
    """

    def accuracy(name: str) -> float | None:
        rows = [rec for rec in records if rec["arm"] == name]
        if not rows:
            return None
        return sum(1 for rec in rows if rec["correct"]) / len(rows) * 100

    base = accuracy("top3")
    oracle = accuracy("oracle")
    candidate = accuracy(arm)
    if base is None or oracle is None or candidate is None:
        return None
    ceiling = oracle - base
    if ceiling <= 0:
        return None
    return round((candidate - base) / ceiling, 4)


def selector_verdict(
    *,
    reranked_delta_pp: float,
    reranked_ci_pp: list[float],
    reranked_energy_ratio: float | None,
    top1_delta_pp: float,
    capture: float | None,
) -> dict[str, Any]:
    """Apply the pre-registered selector screen rule.

    PROMISING: the reranked single passage gains at least +5 pp over top-3
    with a CI excluding zero and no more J/correct. SELECTOR_NOT_NEEDED when
    plain BM25 top-1 is within 2 pp of the reranked arm. KILL otherwise.
    """
    if reranked_delta_pp >= 5.0 and reranked_ci_pp[0] > 0.0:
        if reranked_energy_ratio is not None and reranked_energy_ratio > 1.0:
            return {
                "verdict": "KILL",
                "reasons": [f"energy ratio {reranked_energy_ratio} above 1.00x"],
            }
        if reranked_delta_pp - top1_delta_pp <= 2.0:
            return {
                "verdict": "SELECTOR_NOT_NEEDED",
                "reasons": ["BM25 top-1 is within 2 pp of the reranked pick"],
            }
        return {
            "verdict": "PROMISING",
            "reasons": [],
            "capture_fraction": capture,
        }
    if reranked_delta_pp <= 0.0 and top1_delta_pp <= 0.0:
        return {
            "verdict": "KILL",
            "reasons": ["neither single-passage arm beats showing top-3"],
        }
    return {
        "verdict": "INCONCLUSIVE",
        "reasons": ["single-passage gain below the +5 pp bar or CI includes zero"],
    }


def top1_confirmation_verdict(
    *,
    delta_pp: float,
    ci_pp: list[float],
    energy_ratio_value: float | None,
) -> dict[str, Any]:
    """Pre-registered rule for the first-use top-1 confirmation screen.

    CONFIRMED: paired gain at least +5 pp over top-3 with a CI excluding zero
    and J/correct at most 0.60x (validation measured 0.3411x). REFUTED when
    the gain is at or below zero or the energy ratio exceeds 1.00x.
    """
    if delta_pp <= 0.0 or (energy_ratio_value is not None and energy_ratio_value > 1.0):
        return {
            "verdict": "REFUTED",
            "reasons": [
                f"delta {delta_pp} pp / energy ratio {energy_ratio_value} negate the top-1 gain"
            ],
        }
    if (
        delta_pp >= 5.0
        and ci_pp[0] > 0.0
        and energy_ratio_value is not None
        and energy_ratio_value <= 0.60
    ):
        return {"verdict": "CONFIRMED", "reasons": []}
    return {
        "verdict": "INCONCLUSIVE",
        "reasons": ["gain below +5 pp, CI includes zero, or energy above 0.60x"],
    }


def arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: summarize_arm([r for r in records if r["arm"] == name])
        for name in SELECTOR_ARMS
    }
