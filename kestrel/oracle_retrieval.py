"""Hardware-free helpers for the oracle-context retrieval diagnostic.

The diagnostic asks a single question on Kestrel's own data: of the
corpus-grounded items the incumbent answers wrong, how many would it answer
correctly if the gold passage were guaranteed in context? The answer is an
upper bound on everything retrieval work could buy. All helpers are pure
Python.
"""

from __future__ import annotations

import re
from typing import Any, Iterable


def question_text(item: dict[str, Any]) -> str:
    """Return standalone question text, falling back to prompt when missing."""
    explicit = str(item.get("question") or "").strip()
    if explicit:
        return explicit
    prompt = str(item.get("prompt") or "")
    match = re.search(r"Question:\s*(.*?)(?:\nAnswer:|$)", prompt, re.DOTALL)
    return match.group(1).strip() if match else prompt.strip()


def gold_rank(
    hits: Iterable[dict[str, Any]],
    *,
    gold_id: str | None,
    gold_title: str | None,
) -> int | None:
    """Return the 1-based rank of the gold document in ``hits``, or None.

    Matches by article id first, then by title containment, mirroring the
    project's existing BM25 recall audit.
    """
    title = (gold_title or "").strip().lower()
    for position, hit in enumerate(hits, 1):
        article_id = str(hit.get("article_id") or "")
        if gold_id and article_id and article_id == gold_id:
            return position
        hit_title = str(hit.get("title") or "").strip().lower()
        if title and hit_title and (title in hit_title or hit_title in title):
            return position
    return None


def summarize_oracle(rows: list[dict[str, Any]], *, top_k: int = 3) -> dict[str, Any]:
    """Aggregate flip rate and failure classes for the diagnostic.

    Each row must carry ``baseline_correct``, ``oracle_correct`` and
    ``gold_rank`` (None when the gold document is outside the retrieval pool).
    Rows are one per item on the corpus-grounded slice.
    """
    if not rows:
        raise ValueError("no rows to summarize")
    total = len(rows)
    wrong = [row for row in rows if not row["baseline_correct"]]
    flips = [row for row in wrong if row["oracle_correct"]]
    recall_miss = [row for row in wrong if row["gold_rank"] is None]
    rank_miss = [
        row
        for row in wrong
        if row["gold_rank"] is not None and int(row["gold_rank"]) > top_k
    ]
    generator_limit = [
        row
        for row in wrong
        if row["gold_rank"] is not None and int(row["gold_rank"]) <= top_k
    ]

    def share(count: int) -> float:
        return round(count / total * 100, 2)

    return {
        "items": total,
        "baseline_correct": sum(1 for row in rows if row["baseline_correct"]),
        "baseline_accuracy_pct": share(
            sum(1 for row in rows if row["baseline_correct"])
        ),
        "wrong": len(wrong),
        "oracle_flips": len(flips),
        "flip_pp_of_slice": share(len(flips)),
        "oracle_accuracy_pct": share(sum(1 for row in rows if row["oracle_correct"])),
        "failure_classes": {
            "recall_miss": len(recall_miss),
            "rank_miss": len(rank_miss),
            "generator_limit": len(generator_limit),
        },
        "top_k": top_k,
    }


def oracle_verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered diagnostic rule.

    At or above +5 pp of the slice, fund a reranker arm; below +2 pp, close the
    retrieval line; between the two, run the reranker only with an owner
    decision.
    """
    flips = float(summary["flip_pp_of_slice"])
    classes = summary["failure_classes"]
    if flips >= 5.0:
        verdict = "FUND_RERANKER"
        note = "gold context recovers at least 5 pp of the slice"
    elif flips < 2.0:
        verdict = "CLOSE_RETRIEVAL"
        note = "gold context recovers under 2 pp; the store is not the ceiling"
    else:
        verdict = "CONDITIONAL"
        note = "between 2 and 5 pp; reranker needs an owner decision"
    return {
        "verdict": verdict,
        "note": note,
        "flip_pp_of_slice": flips,
        "reranker_ceiling_pp": round(classes["rank_miss"] / summary["items"] * 100, 2),
    }
