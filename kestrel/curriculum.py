"""Hardware-free helpers for the difficulty-ordered GRPO curriculum screen.

Items are banded by the frozen student's probed pass rate and trained
easy -> medium -> hard in stages. Reward, prompts, scorer and model are
unchanged from the earlier GRPO arm; only item selection/order differs.
"""

from __future__ import annotations

import random
from typing import Any

STAGES = ("easy", "medium", "hard")


def assign_band(pass_rate: float) -> str:
    """Map a probed pass rate to a curriculum band ('excluded' when unsolvable)."""
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"pass_rate outside [0, 1]: {pass_rate}")
    if pass_rate == 0.0:
        return "excluded"
    if pass_rate >= 0.75:
        return "easy"
    if pass_rate >= 0.25:
        return "medium"
    return "hard"


def split_stages(
    items: list[dict[str, Any]],
    pass_rates: dict[str, float],
    *,
    seed: int = 20260102,
) -> dict[str, list[dict[str, Any]]]:
    """Split items into curriculum stages by probed pass rate.

    Within a stage the order is a seeded shuffle, so stage membership is the
    only treatment. Items without a probed rate are excluded (counted by the
    caller via stage_counts on the returned 'excluded' list).
    """
    grouped: dict[str, list[dict[str, Any]]] = {
        stage: [] for stage in (*STAGES, "excluded")
    }
    for item in items:
        rate = pass_rates.get(str(item.get("item_id", "")))
        band = "excluded" if rate is None else assign_band(float(rate))
        grouped[band].append(item)
    rng = random.Random(seed)
    for stage in STAGES:
        rng.shuffle(grouped[stage])
    return grouped


def stage_counts(stages: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Item counts per stage including excluded."""
    return {stage: len(items) for stage, items in stages.items()}


def curriculum_screen_verdict(
    *,
    delta_pp: float,
    ci_pp: list[float],
    energy_ratio_value: float | None,
) -> dict[str, Any]:
    """Pre-registered screen rule for the curriculum arm vs same-session B0.

    PROMISING: gain at least +3 pp with the paired CI excluding zero at no
    more than 1.00x B0 J/correct. KILL: gain below +1 pp or energy above
    1.30x. Otherwise INCONCLUSIVE.
    """
    reasons: list[str] = []
    if delta_pp < 1.0:
        reasons.append(f"gain {delta_pp} pp below +1 pp kill bar")
    if energy_ratio_value is None or energy_ratio_value > 1.30:
        reasons.append(f"energy ratio {energy_ratio_value} above 1.30x kill bar")
    if reasons:
        return {"verdict": "KILL", "reasons": reasons}
    if delta_pp >= 3.0 and ci_pp[0] > 0.0 and energy_ratio_value <= 1.00:
        return {"verdict": "PROMISING", "reasons": []}
    return {
        "verdict": "INCONCLUSIVE",
        "reasons": [
            "gain between +1 and +3 pp, CI includes zero, or energy above 1.00x"
        ],
    }
