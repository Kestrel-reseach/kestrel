"""Hardware-free tests for retrieval-imitation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from kestrel.memory_imitation import STORE_SYSTEM_PROMPT, answer_nll, build_store_prompt


class _Tensor:
    def __init__(self, values: object) -> None:
        self.arr = np.asarray(values, dtype=float)
        self.shape = self.arr.shape

    def float(self) -> "_Tensor":
        return self

    def log_softmax(self, dim: int = -1) -> "_Tensor":
        shifted = self.arr - np.max(self.arr, axis=dim, keepdims=True)
        return _Tensor(shifted - np.log(np.exp(shifted).sum(axis=dim, keepdims=True)))

    def unsqueeze(self, dim: int) -> "_Tensor":
        return _Tensor(np.expand_dims(self.arr, axis=dim))

    def gather(self, dim: int, index: "_Tensor") -> "_Tensor":
        return _Tensor(np.take_along_axis(self.arr, index.arr.astype(int), axis=dim))

    def squeeze(self) -> "_Tensor":
        return _Tensor(np.squeeze(self.arr))

    def mean(self) -> "_Tensor":
        return _Tensor(np.mean(self.arr))

    def __neg__(self) -> "_Tensor":
        return _Tensor(-self.arr)


class _Tokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False and add_generation_prompt is True
        assert messages[0]["content"] == STORE_SYSTEM_PROMPT
        return "[SYSTEM]\n" + messages[1]["content"] + "\n[ASSISTANT]\n"


def test_build_store_prompt_includes_context_and_answer_prefill() -> None:
    prompt = build_store_prompt(_Tokenizer(), "What is X?", "X is Y")
    assert "Context:\nX is Y\n\nQuestion: What is X?\nAnswer:" in prompt
    assert prompt.endswith("Answer:")


def test_answer_nll_matches_manual_computation() -> None:
    logits = _Tensor([[[2.0, 0.0], [0.0, 1.0]]])
    ids = _Tensor([[0, 1]])
    got = answer_nll(logits, ids)
    log_probs = np.log(
        np.exp(logits.arr[0]) / np.exp(logits.arr[0]).sum(axis=-1, keepdims=True)
    )
    expected = -(log_probs[0, 0] + log_probs[1, 1]) / 2
    assert np.isclose(got.arr, expected)


def test_answer_nll_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        answer_nll(_Tensor([[1.0, 2.0]]), _Tensor([[0, 1, 0]]))
