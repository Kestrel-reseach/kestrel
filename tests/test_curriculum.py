"""Hardware-free tests for the curriculum helpers."""

from __future__ import annotations

from kestrel.curriculum import (
    assign_band,
    curriculum_screen_verdict,
    split_stages,
    stage_counts,
)


def _items() -> list[dict[str, object]]:
    return [
        {"item_id": "easy1", "group": "math"},
        {"item_id": "med1", "group": "math"},
        {"item_id": "hard1", "group": "math"},
        {"item_id": "zero1", "group": "math"},
        {"item_id": "missing1", "group": "math"},
    ]


def test_assign_band_bounds() -> None:
    assert assign_band(1.0) == "easy"
    assert assign_band(0.75) == "easy"
    assert assign_band(0.5) == "medium"
    assert assign_band(0.25) == "medium"
    assert assign_band(0.1) == "hard"
    assert assign_band(0.0) == "excluded"


def test_split_stages_counts_and_determinism() -> None:
    rates = {"easy1": 0.9, "med1": 0.5, "hard1": 0.1, "zero1": 0.0}
    first = split_stages(_items(), rates)
    second = split_stages(_items(), rates)
    assert stage_counts(first) == {
        "easy": 1,
        "medium": 1,
        "hard": 1,
        "excluded": 2,
    }
    assert [i["item_id"] for i in first["easy"]] == [
        i["item_id"] for i in second["easy"]
    ]


def test_screen_verdict_rule() -> None:
    promising = curriculum_screen_verdict(
        delta_pp=4.0, ci_pp=[1.0, 7.0], energy_ratio_value=0.95
    )
    assert promising["verdict"] == "PROMISING"
    kill = curriculum_screen_verdict(
        delta_pp=0.5, ci_pp=[-2.0, 3.0], energy_ratio_value=1.0
    )
    assert kill["verdict"] == "KILL"
    inconclusive = curriculum_screen_verdict(
        delta_pp=2.0, ci_pp=[-1.0, 5.0], energy_ratio_value=1.1
    )
    assert inconclusive["verdict"] == "INCONCLUSIVE"
