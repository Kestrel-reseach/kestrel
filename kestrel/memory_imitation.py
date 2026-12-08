"""Hardware-free helpers for retrieval-imitation training.

The model is trained on prompts that contain retrieved evidence and evaluated
on the same questions without evidence, so any gain must come from parameters
rather than a live store at inference. Helpers are duck-typed for tests.
"""

from __future__ import annotations

from typing import Any

STORE_SYSTEM_PROMPT = (
    "You are a factual question answering assistant. Answer with only the "
    "direct factual value (e.g. date, number, or name). Do not write full "
    "sentences or explanations."
)


def build_store_prompt(tokenizer: Any, question: str, context: str) -> str:
    """Canonical chat-template prompt with retrieved context and Answer: prefill."""
    user = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    messages = [
        {"role": "system", "content": STORE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    return (
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        + "Answer:"
    )


def answer_nll(logits: Any, answer_ids: Any) -> Any:
    """Mean negative log-likelihood of answer tokens.

    ``logits`` has shape [1, T, V] and covers the answer positions;
    ``answer_ids`` has shape [1, T].
    """
    if logits.shape[0] != 1 or answer_ids.shape[0] != 1:
        raise ValueError("only batch size one is supported")
    if logits.shape[1] != answer_ids.shape[1]:
        raise ValueError("logits and answer_ids must cover the same positions")
    log_probs = logits.float().log_softmax(dim=-1)
    selected = log_probs.gather(dim=-1, index=answer_ids.unsqueeze(-1)).squeeze()
    return -selected.mean()
