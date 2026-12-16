"""Hardware-free tests for the Kestrel-Lite demo assembly."""

from __future__ import annotations

from typing import Any

from scripts.demo_kestrel_lite import answer_question, assemble_prompt


class _FakeRetriever:
    def retrieve(self, question: str, top_k: int = 1) -> list[dict[str, Any]]:
        return [
            {
                "rank": 1,
                "title": "Example",
                "text": "Example facts.",
                "article_id": "x",
            },
            {
                "rank": 2,
                "title": "Other",
                "text": "Distractor text.",
                "article_id": "y",
            },
        ][:top_k]


class _FakeLLM:
    def create_completion(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["prompt"].startswith("Context:\n[1] Example:")
        assert "Distractor" not in kwargs["prompt"]
        return {
            "choices": [{"text": " Example answer."}],
            "usage": {"completion_tokens": 3},
        }


def test_assemble_prompt_uses_top1_by_default() -> None:
    hits = _FakeRetriever().retrieve("q?", top_k=3)
    prompt = assemble_prompt("q?", hits)
    assert "[1] Example:" in prompt
    assert "Distractor text." not in prompt
    assert prompt.endswith("Question: q?\nAnswer:")


def test_answer_question_end_to_end_shape() -> None:
    row = answer_question(_FakeLLM(), "q?", _FakeRetriever())
    assert row["answer"] == "Example answer."
    assert row["retrieval_hits"] == 1
    assert row["tokens_generated"] == 3
    assert row["latency_ms"] >= 0


def test_answer_question_forwards_max_tokens() -> None:
    seen: list[int] = []

    class _CaptureLLM(_FakeLLM):
        def create_completion(self, **kwargs: Any) -> dict[str, Any]:
            seen.append(int(kwargs["max_tokens"]))
            return super().create_completion(**kwargs)

    answer_question(_CaptureLLM(), "q?", _FakeRetriever())
    answer_question(_CaptureLLM(), "q?", _FakeRetriever(), max_tokens=200)
    assert seen == [128, 200]
