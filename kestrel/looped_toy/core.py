"""Hardware-free helpers for the looped-core toy (PLAN Step 8).

The toy is a tiny recurrent core trained from scratch on synthetic checkable
tasks. Helpers here are pure Python so compute accounting and halting decisions
are testable without torch. The model itself is built inside the runner.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToyConfig:
    vocab: int = 16
    width: int = 24
    hidden: int = 48
    loops: int = 2


def loop_flops(config: ToyConfig, loops: int) -> int:
    """Forward FLOPs for one token through prelude + loops + coda."""
    if loops <= 0:
        raise ValueError("loops must be positive")
    prelude = config.width * config.hidden
    recurrent = loops * (config.hidden * config.hidden + config.width * config.hidden)
    coda = config.hidden * config.vocab
    return 2 * (prelude + recurrent + coda)


def dense_width_for_matched_flops(config: ToyConfig, depth: int) -> int:
    """Smallest dense width whose depth-layer forward FLOPs reach the looped core."""
    target = loop_flops(config, config.loops)
    for width in range(1, config.hidden * 4 + 1):
        flops = 2 * depth * (width * width + width * config.vocab)
        if flops >= target:
            return width
    raise ValueError("no matched-FLOPs dense width found")


def choose_depth(score: float, threshold: float, max_depth: int) -> int:
    """Gated halting depth: stop early only when score clears the threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    return 1 if score >= threshold else max_depth


def make_synthetic_pairs(n: int, seed: int) -> list[tuple[int, int, int]]:
    """Deterministic (a, b, (a+b) mod 10) triples from a 10-digit vocabulary."""
    rng = random.Random(seed)
    pairs = [(rng.randrange(10), rng.randrange(10)) for _ in range(n)]
    return [(a, b, (a + b) % 10) for a, b in pairs]


def correctness(logits: Any, target: int) -> bool:
    """Whether argmax of a small vocab-logit vector equals the target id."""
    values = [float(v) for v in logits]
    return values.index(max(values)) == target
