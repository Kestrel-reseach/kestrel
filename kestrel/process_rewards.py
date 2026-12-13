"""Hardware-free hybrid (outcome + process) reward helpers.

The process term is a cheap structural proxy: an outcome-correct completion
earns a small bonus only when it also shows traceable work (intermediate
lines before the final answer for math, a code block for code, a bare option
letter for MCQ). It never outweighs correctness and never pays for a wrong
answer, so the outcome term stays dominant by construction.
"""

from __future__ import annotations

from typing import Any, Callable

from kestrel.phase1_rewards import CORRECT_REWARD, format_ok

PROCESS_BONUS = 0.1
ExtractFn = Callable[[dict[str, Any], str], tuple[Any, bool]]


def has_intermediate_work(item: dict[str, Any], completion: str) -> bool:
    """Return True when the completion shows steps beyond the bare answer."""
    group = str(item.get("group", ""))
    lines = [line.strip() for line in completion.strip().splitlines() if line.strip()]
    if group == "math":
        work = [line for line in lines if "final answer" not in line.lower()]
        return len(work) >= 1
    if group == "code":
        return "def " in completion or "```" in completion
    if group in ("science_mcq", "knowledge_mcq"):
        return bool(lines) and lines[0][0].upper() in "ABCD"
    return bool(lines)


def hybrid_reward(
    item: dict[str, Any], completion: str, *, extractor: ExtractFn
) -> float:
    """Outcome reward (1.0) plus a small process bonus for correct traces only."""
    _, is_correct = extractor(item, completion)
    if not is_correct:
        return 0.0
    score = CORRECT_REWARD
    if format_ok(item, completion) and has_intermediate_work(item, completion):
        score += PROCESS_BONUS
    return score


def hybrid_reward_batch(
    items: list[dict[str, Any]], completions: list[str], *, extractor: ExtractFn
) -> list[float]:
    """Hybrid rewards for a batch of (item, completion) pairs."""
    if len(items) != len(completions):
        raise ValueError("items and completions must have the same length")
    return [
        hybrid_reward(item, text, extractor=extractor)
        for item, text in zip(items, completions)
    ]
