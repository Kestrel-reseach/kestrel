"""Hardware-free tests for the oracle-retrieval diagnostic helpers."""

from __future__ import annotations

from kestrel.oracle_retrieval import (
    gold_rank,
    oracle_verdict,
    question_text,
    summarize_oracle,
)


def _hits() -> list[dict[str, object]]:
    return [
        {"article_id": "doc_a", "title": "Alpha"},
        {"article_id": "doc_b", "title": "Beta"},
        {"article_id": "doc_c", "title": "Gamma"},
    ]


def test_gold_rank_matches_id_first() -> None:
    assert gold_rank(_hits(), gold_id="doc_b", gold_title="nothing") == 2


def test_gold_rank_falls_back_to_title_containment() -> None:
    assert gold_rank(_hits(), gold_id=None, gold_title="beta") == 2
    assert gold_rank(_hits(), gold_id=None, gold_title="") is None


def test_summarize_splits_failure_classes() -> None:
    rows = [
        {"baseline_correct": True, "oracle_correct": True, "gold_rank": 1},
        {"baseline_correct": False, "oracle_correct": True, "gold_rank": 9},
        {"baseline_correct": False, "oracle_correct": False, "gold_rank": None},
        {"baseline_correct": False, "oracle_correct": True, "gold_rank": 2},
    ]
    summary = summarize_oracle(rows, top_k=3)
    assert summary["items"] == 4
    assert summary["wrong"] == 3
    assert summary["oracle_flips"] == 2
    assert summary["flip_pp_of_slice"] == 50.0
    assert summary["failure_classes"] == {
        "recall_miss": 1,
        "rank_miss": 1,
        "generator_limit": 1,
    }


def test_verdict_thresholds() -> None:
    base = {
        "items": 100,
        "flip_pp_of_slice": 6.0,
        "failure_classes": {"recall_miss": 1, "rank_miss": 4, "generator_limit": 1},
    }
    assert oracle_verdict(base)["verdict"] == "FUND_RERANKER"
    base["flip_pp_of_slice"] = 1.0
    assert oracle_verdict(base)["verdict"] == "CLOSE_RETRIEVAL"
    base["flip_pp_of_slice"] = 3.0
    assert oracle_verdict(base)["verdict"] == "CONDITIONAL"


def test_reranker_ceiling_uses_rank_misses() -> None:
    summary = {
        "items": 200,
        "flip_pp_of_slice": 4.0,
        "failure_classes": {"recall_miss": 2, "rank_miss": 10, "generator_limit": 3},
    }
    assert oracle_verdict(summary)["reranker_ceiling_pp"] == 5.0


def test_question_text_falls_back_to_prompt_when_question_missing() -> None:
    assert (
        question_text({"prompt": "When was Alastair Ravenswood born?"})
        == "When was Alastair Ravenswood born?"
    )
    assert (
        question_text(
            {"prompt": "Passage:\nAlpha.\n\nQuestion: When was X born?\nAnswer:"}
        )
        == "When was X born?"
    )
    assert question_text({"question": " Explicit? ", "prompt": "Other"}) == "Explicit?"
