"""Hardware-free helpers for Suite v3 eval-only Orbit depth-probe scoring.

Validates private probe paths (failing closed on locked splits), enforces
prompt/target BPE boundary alignment without silent truncation, extracts signed
integer answers, and aggregates exact-match accuracy and target-token cross-
entropy loss per depth and probe family.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kestrel.orbit_core import OrbitConfig, b1_plain_layers

_INT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.\-+])(?<!\d,)-?\d+(?!(?:\.\d|,\d|[A-Za-z0-9_\-+]))"
)
_EXPR_PATTERN = re.compile(r"[=()%*/+]|\s-\s")


def assert_not_locked_path(path: Path) -> None:
    """Fail closed if a caller points to a locked evaluation partition."""
    name = path.name.lower()
    parts = [part.lower() for part in path.parts[:-1]]
    if "locked" in name or any(
        part == "locked" or part.startswith("locked_") or part.endswith("_locked")
        for part in parts
    ):
        raise ValueError(
            f"Refusing locked partition path ({path}); keep locked splits untouched."
        )


def load_probe_items(path: Path) -> list[dict[str, Any]]:
    """Load and validate Suite v3 depth probes from JSONL."""
    assert_not_locked_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing probe file: {path}")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            for key in ("probe_type", "depth", "prompt", "target"):
                if key not in row:
                    raise ValueError(
                        f"Missing required key {key!r} in {path} line {line_no}"
                    )
            int(row["depth"])
            items.append(row)
    if not items:
        raise ValueError(f"No probes found in {path}")
    return items


def extract_probe_answer(generated: str) -> str:
    """Extract the first standalone signed integer from the first non-empty line.

    Rejects digits glued to variable names, hyphens, decimals, or comma-grouped
    numbers (e.g. ``x5``, ``18-30``, ``42.5``, ``1,000``), as well as unfinished
    equations or arithmetic expressions (e.g. ``x10 = x5 + 10``, ``15) % 0``).
    """
    stripped = generated.strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0]
    if _EXPR_PATTERN.search(first_line) is not None:
        return ""
    match = _INT_PATTERN.search(first_line)
    return match.group(0) if match is not None else ""


def encode_probe_pair(
    prompt: str,
    target: str,
    encode_fn: Callable[[str], list[int]],
    *,
    max_seq: int,
) -> tuple[list[int], list[int]]:
    """Encode prompt prefix and aligned target tokens without silent truncation."""
    prompt_clean = prompt.rstrip()
    target_clean = target.strip()
    if not prompt_clean or not target_clean:
        raise ValueError("Probe prompt and target must both be non-empty")

    prompt_ids = [int(i) for i in encode_fn(prompt_clean)]
    full_ids = [int(i) for i in encode_fn(f"{prompt_clean} {target_clean}")]
    if full_ids[: len(prompt_ids)] == prompt_ids and len(full_ids) > len(prompt_ids):
        target_ids = full_ids[len(prompt_ids) :]
    else:
        target_ids = [int(i) for i in encode_fn(f" {target_clean}")]
        full_ids = prompt_ids + target_ids

    if not prompt_ids or not target_ids:
        raise ValueError("Tokenizer produced empty prompt or target token IDs")
    if len(full_ids) > max_seq:
        raise ValueError(
            f"Encoded probe length {len(full_ids)} exceeds max_seq={max_seq}"
        )
    return prompt_ids, target_ids


def resolve_variant_eval_config(base_cfg: OrbitConfig, variant: str) -> OrbitConfig:
    """Resolve the model OrbitConfig for a checkpoint variant."""
    if variant == "B1":
        return OrbitConfig(
            vocab=base_cfg.vocab,
            d_model=base_cfg.d_model,
            n_layers_total=b1_plain_layers(base_cfg),
            n_heads=base_cfg.n_heads,
            d_ff=base_cfg.d_ff,
            max_seq=base_cfg.max_seq,
            loop_count=base_cfg.loop_count,
        )
    return base_cfg


def _summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    items = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    token_count = sum(int(row["target_token_count"]) for row in rows)
    nll_sum = sum(float(row["target_nll_sum"]) for row in rows)
    return {
        "items": items,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / items, 2) if items else 0.0,
        "target_tokens": token_count,
        "mean_target_loss": round(nll_sum / token_count, 4) if token_count else None,
    }


def aggregate_probe_metrics(
    items: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    *,
    max_shallow_depth: int = 4,
) -> dict[str, Any]:
    """Aggregate probe accuracy and token-weighted target loss across depths and types."""
    if len(items) != len(outcomes):
        raise ValueError(
            f"Length mismatch: {len(items)} items vs {len(outcomes)} outcomes"
        )
    if not items:
        raise ValueError("Cannot aggregate empty probe list")

    by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shallow: list[dict[str, Any]] = []
    deep: list[dict[str, Any]] = []

    for item, outcome in zip(items, outcomes, strict=True):
        depth = int(item["depth"])
        probe_type = str(item["probe_type"])
        by_depth[depth].append(outcome)
        by_type[probe_type].append(outcome)
        if depth <= max_shallow_depth:
            shallow.append(outcome)
        else:
            deep.append(outcome)

    return {
        "overall": _summarize_bucket(outcomes),
        "shallow_in_dist": _summarize_bucket(shallow),
        "deep_extrapolation": _summarize_bucket(deep),
        "by_depth": {str(d): _summarize_bucket(by_depth[d]) for d in sorted(by_depth)},
        "by_type": {t: _summarize_bucket(by_type[t]) for t in sorted(by_type)},
    }
