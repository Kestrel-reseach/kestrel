"""Hardware-free tests for the inference-overlay helpers."""

from __future__ import annotations

from typing import Any

from kestrel.overlay import modal_answer, overlay_verdict, paired_overlay, choose_sample


def _extractor(item: dict[str, Any], completion: str) -> tuple[Any, bool]:
    answer = completion.strip().rsplit(":", 1)[-1].strip()
    return answer, answer == item["target"]


def test_modal_answer_tie_keeps_first_seen() -> None:
    assert modal_answer(["b", "a", "b", "a"]) == "b"
    assert modal_answer(["x"]) == "x"


def test_choose_sample_votes_on_math() -> None:
    item = {"group": "math", "target": "5"}
    samples = ["work\nFinal Answer: 4", "work\nFinal Answer: 5", "Final Answer: 5"]
    chosen, extracted, correct = choose_sample(samples, item, _extractor)
    assert extracted == "5" and correct is True
    assert chosen == samples[1]


def test_choose_sample_code_falls_back_to_first() -> None:
    item = {"group": "code", "target": "def f():\n    return 1"}
    samples = ["def f():\n    return 1", "def f():\n    return 2"]
    chosen, _, correct = choose_sample(samples, item, _extractor)
    assert chosen == samples[0]


def _records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for idx, item_id in enumerate(("a", "b", "c", "d")):
        for arm, correct in (("greedy", idx == 0), ("majority", idx < 3)):
            records.append(
                {"item_id": item_id, "group": "math", "arm": arm, "correct": correct}
            )
    return records


def test_paired_overlay_and_verdict() -> None:
    paired = paired_overlay(_records())
    assert paired["delta_pp"] == 50.0
    assert (
        overlay_verdict(delta_pp=4.0, ci_pp=[1.0, 7.0], energy_ratio_value=3.0)[
            "verdict"
        ]
        == "DEMO_LIFT"
    )
    assert (
        overlay_verdict(delta_pp=0.5, ci_pp=[-1.0, 2.0], energy_ratio_value=3.0)[
            "verdict"
        ]
        == "INCONCLUSIVE"
    )
    assert (
        overlay_verdict(delta_pp=-1.0, ci_pp=[-3.0, 1.0], energy_ratio_value=3.0)[
            "verdict"
        ]
        == "NO_LIFT"
    )
