"""Hardware-free rejection-sampling filter for SynthSelf-style synthetic data.

An aligner proposes completions for train items; only completions the frozen
extractor scores correct are kept, at most a fixed cap per item, with exact
duplicates removed. Pure Python so selection logic is testable without models.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def select_synthetic(
    records: list[dict[str, Any]], *, per_item_cap: int = 2
) -> list[dict[str, Any]]:
    """Keep correct, deduplicated synthetic completions up to a per-item cap.

    Each record must carry item_id, completion and correct (bool, from the
    frozen extractor). Order is preserved; first correct unique completions
    per item win.
    """
    if per_item_cap <= 0:
        raise ValueError("per_item_cap must be positive")
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    per_item: Counter[str] = Counter()
    for record in records:
        if not record.get("correct"):
            continue
        item_id = str(record["item_id"])
        text = str(record["completion"]).strip()
        if not text:
            continue
        key = (item_id, text)
        if key in seen or per_item[item_id] >= per_item_cap:
            continue
        seen.add(key)
        per_item[item_id] += 1
        kept.append(
            {
                "item_id": item_id,
                "group": str(record.get("group", "")),
                "completion": str(record["completion"]),
            }
        )
    return kept


def selection_stats(
    records: list[dict[str, Any]], kept: list[dict[str, Any]]
) -> dict[str, int]:
    """Aggregate funnel counts for a synthetic generation run (no item text)."""
    proposed = len(records)
    correct = sum(1 for record in records if record.get("correct"))
    items_with_keep = len({str(record["item_id"]) for record in kept})
    return {
        "proposed": proposed,
        "extractor_correct": correct,
        "kept": len(kept),
        "items_with_kept_completion": items_with_keep,
        "acceptance_pct": round(correct / proposed * 100, 2) if proposed else 0.0,
    }
