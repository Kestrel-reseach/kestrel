"""Token-level on-policy distillation helpers.

The estimator follows the standard sampled-token OPD objective: the student
samples its own rollout, the teacher scores those tokens, and the reverse-KL
gradient is the detached log-probability ratio times the student log-prob.
Helpers are duck-typed so the arithmetic is testable without torch; the runner
passes torch tensors and calls .backward() on the returned loss.
"""

from __future__ import annotations

import random
from typing import Any


def completion_token_logprobs(logits: Any, input_ids: Any, prompt_len: int) -> Any:
    """Return log pi(y_t | prefix) for each completion token.

    logits has shape [1, L, V] (or [1, count + 1, V] when sliced via
    ``logits_to_keep``); input_ids has shape [1, L]. Token at position
    p is predicted by logits at position p-1, so completion tokens
    ``input_ids[prompt_len:]`` are predicted by ``logits[prompt_len-1:-1]``.
    """
    if prompt_len <= 0 or prompt_len >= input_ids.shape[1]:
        raise ValueError("prompt_len must be in (0, sequence length)")
    if logits.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError("only batch size one is supported")
    count = input_ids.shape[1] - prompt_len
    seq_len = logits.shape[1]
    if seq_len == input_ids.shape[1]:
        start = prompt_len - 1
    elif seq_len == count + 1:
        start = 0
    else:
        raise ValueError(
            "logits sequence length must match input_ids or completion + 1"
        )
    # Slice before the float/log_softmax: keeping only completion positions
    # avoids materialising a full-sequence [1, L, V] float distribution.
    selected = logits[:, start : start + count]
    log_probs = selected.float().log_softmax(dim=-1)
    targets = input_ids[:, prompt_len:].unsqueeze(-1)
    return log_probs.gather(dim=-1, index=targets).squeeze()


def opd_loss(student_logprobs: Any, teacher_logprobs: Any) -> Any:
    """Detached reward (student - teacher) times student log-prob, averaged.

    Minimising this follows the gradient of KL(student || teacher) under the
    sampled-token estimator. A teacher token preferred over the student's
    sample makes the reward negative, so gradient descent raises its log-prob.
    """
    if student_logprobs.shape != teacher_logprobs.shape:
        raise ValueError("student and teacher log-probs must have the same shape")
    rewards = student_logprobs.detach() - teacher_logprobs.detach()
    return (rewards * student_logprobs).mean()


def train_order(n_items: int, steps: int, seed: int) -> list[int]:
    """Deterministic seeded cycle over train item indices."""
    if n_items <= 0 or steps <= 0:
        return []
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    return [order[i % n_items] for i in range(steps)]


def delta_opd_loss(
    student_logprobs: Any,
    post_logprobs: Any,
    pre_logprobs: Any,
    *,
    clamp: float | None = None,
) -> Any:
    """Sampled-token Delta-OPD loss.

    The reward is the teacher's RL-induced policy shift, log q_post - log q_pre,
    rather than the absolute teacher/student gap. Minimising
    ``-delta.detach() * log pi_student`` increases the probability of tokens the
    RL teacher boosted relative to its own pre-RL base.
    """
    if not (student_logprobs.shape == post_logprobs.shape == pre_logprobs.shape):
        raise ValueError("student, post and pre log-probs must have the same shape")
    delta = post_logprobs.detach() - pre_logprobs.detach()
    if clamp is not None:
        delta = delta.clamp(-clamp, clamp)
    return -(delta * student_logprobs).mean()


def select_hard_items(pass_rates: list[float], limit: int, seed: int) -> list[int]:
    """Deterministically choose items with 0 < pass rate < 1 (hard but solvable)."""
    if limit <= 0:
        return []
    eligible = [i for i, rate in enumerate(pass_rates) if 0.0 < rate < 1.0]
    random.Random(seed).shuffle(eligible)
    return eligible[:limit]
