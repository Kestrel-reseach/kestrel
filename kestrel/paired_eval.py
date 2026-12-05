"""Hardware-free helpers for the paired evaluation harness.

The harness runs every arm on every item in one process, with a deterministic
interleaved order, so session drift cannot masquerade as a treatment effect.
All helpers are pure Python so they are testable without torch or GPU access.
"""

from __future__ import annotations

import math
import random
from typing import Any


def interleave_items(n_items: int, n_arms: int, seed: int) -> list[tuple[int, int]]:
    """Return (item_index, arm_index) pairs in a seeded interleaved order."""
    if n_items <= 0 or n_arms <= 0:
        return []
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    return [(item, arm) for item in order for arm in range(n_arms)]


def paired_bootstrap_ci(
    diffs: list[float], *, n_boot: int = 10_000, seed: int = 20260102
) -> tuple[float, float]:
    """95% percentile bootstrap CI for the mean paired difference, in points.

    ``diffs`` are per-item differences as fractions (1, 0, -1 for correctness);
    the returned bounds are multiplied by 100 so they are percentage points.
    """
    if not diffs or n_boot <= 0:
        raise ValueError("diffs and n_boot must be non-empty/positive")
    rng = random.Random(seed)
    n = len(diffs)
    means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return (
        round(means[int(0.025 * n_boot)] * 100, 2),
        round(means[int(0.975 * n_boot)] * 100, 2),
    )


def paired_se_pp(diffs: list[float]) -> float:
    """Standard error of the mean paired difference, in percentage points.

    ``diffs`` are per-item differences expressed as fractions (for example
    1, 0 or -1 for correctness, or a J/correct difference divided by 100).
    """
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return round(math.sqrt(variance / n) * 100, 4)


def summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Privacy-clean aggregate for one arm; no item text or raw outputs."""
    if not records:
        raise ValueError("no records to summarize")
    correct = sum(1 for rec in records if rec["correct"])
    net = sum(float(rec["net_energy_joules"]) for rec in records)
    wall = sorted(float(rec["wall_time_ms"]) for rec in records)
    return {
        "items": len(records),
        "correct": correct,
        "accuracy_pct": round(correct / len(records) * 100, 2),
        "net_energy_joules": round(net, 2),
        "net_joules_per_correct": round(net / correct, 2) if correct else None,
        "latency_p50_ms": round(wall[len(wall) // 2], 2),
        "tokens_generated": sum(int(rec["tokens_generated"]) for rec in records),
        "truncated": sum(1 for rec in records if rec.get("truncated")),
    }
