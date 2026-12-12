"""Hardware-free tests for the selector/top-1 screen helpers."""

from __future__ import annotations

from kestrel.selector_screen import (
    SELECTOR_ARMS,
    arm_summary,
    best_index,
    capture_fraction,
    context_prompt,
    paired_vs_top3,
    selector_verdict,
    top1_confirmation_verdict,
)


def _records() -> list[dict[str, object]]:
    # top3 correct on a only; top1/oracle on a+b; reranked on a+b+c partly.
    correct = {
        "top3": (True, False, False, False),
        "top1": (True, True, False, False),
        "reranked": (True, True, True, False),
        "oracle": (True, True, True, True),
    }
    energy = {"top3": 100.0, "top1": 40.0, "reranked": 40.0, "oracle": 40.0}
    records: list[dict[str, object]] = []
    for idx, item_id in enumerate(("a", "b", "c", "d")):
        for arm in SELECTOR_ARMS:
            records.append(
                {
                    "item_id": item_id,
                    "group": "knowledge_qa",
                    "arm": arm,
                    "correct": correct[arm][idx],
                    "net_energy_joules": energy[arm],
                    "wall_time_ms": 100.0,
                    "tokens_generated": 20,
                    "truncated": False,
                }
            )
    return records


def test_context_prompt_mirrors_deployed_format() -> None:
    prompt = context_prompt("When?", [{"rank": 1, "title": "T", "text": "Alpha."}])
    assert prompt == "Context:\n[1] T: Alpha.\n\nQuestion: When?\nAnswer:"


def test_best_index_picks_max() -> None:
    assert best_index([0.1, 0.9, 0.2]) == 1


def test_paired_deltas_and_capture() -> None:
    records = _records()
    assert paired_vs_top3(records, "reranked")["delta_pp"] == 50.0
    assert paired_vs_top3(records, "top1")["delta_pp"] == 25.0
    assert capture_fraction(records, "top1") == 0.3333
    assert capture_fraction(records, "reranked") == 0.6667
    assert set(arm_summary(records)) == set(SELECTOR_ARMS)


def test_verdict_promising() -> None:
    verdict = selector_verdict(
        reranked_delta_pp=8.0,
        reranked_ci_pp=[3.0, 13.0],
        reranked_energy_ratio=0.8,
        top1_delta_pp=2.0,
        capture=0.6,
    )
    assert verdict["verdict"] == "PROMISING"


def test_verdict_selector_not_needed_when_top1_matches() -> None:
    verdict = selector_verdict(
        reranked_delta_pp=8.0,
        reranked_ci_pp=[3.0, 13.0],
        reranked_energy_ratio=0.8,
        top1_delta_pp=7.0,
        capture=0.6,
    )
    assert verdict["verdict"] == "SELECTOR_NOT_NEEDED"


def test_top1_confirmation_rule() -> None:
    ok = top1_confirmation_verdict(
        delta_pp=15.0, ci_pp=[8.0, 22.0], energy_ratio_value=0.34
    )
    assert ok["verdict"] == "CONFIRMED"
    refuted = top1_confirmation_verdict(
        delta_pp=-1.0, ci_pp=[-6.0, 4.0], energy_ratio_value=0.4
    )
    assert refuted["verdict"] == "REFUTED"
    weak = top1_confirmation_verdict(
        delta_pp=3.0, ci_pp=[-2.0, 8.0], energy_ratio_value=0.7
    )
    assert weak["verdict"] == "INCONCLUSIVE"


def test_verdict_kill_when_nothing_beats_top3() -> None:
    verdict = selector_verdict(
        reranked_delta_pp=-1.0,
        reranked_ci_pp=[-4.0, 2.0],
        reranked_energy_ratio=0.9,
        top1_delta_pp=-2.0,
        capture=0.0,
    )
    assert verdict["verdict"] == "KILL"
