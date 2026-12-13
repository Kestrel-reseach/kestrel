"""Hardware-free tests for synthetic selection and hybrid rewards."""

from __future__ import annotations

from typing import Any

from kestrel.process_rewards import has_intermediate_work, hybrid_reward
from kestrel.synth_self import select_synthetic, selection_stats


def _extractor(item: dict[str, Any], completion: str) -> tuple[Any, bool]:
    answer = completion.strip().rsplit(":", 1)[-1].strip().strip("`")
    return answer, answer == item["target"]


def test_select_synthetic_filters_dedups_and_caps() -> None:
    records = [
        {"item_id": "a", "group": "math", "completion": "1+1=2", "correct": True},
        {"item_id": "a", "group": "math", "completion": "1+1=2", "correct": True},
        {"item_id": "a", "group": "math", "completion": "two", "correct": False},
        {"item_id": "a", "group": "math", "completion": "2", "correct": True},
        {"item_id": "a", "group": "math", "completion": "two!", "correct": True},
        {"item_id": "b", "group": "math", "completion": "x", "correct": True},
    ]
    kept = select_synthetic(records, per_item_cap=2)
    assert [row["completion"] for row in kept] == ["1+1=2", "2", "x"]
    stats = selection_stats(records, kept)
    assert stats["proposed"] == 6
    assert stats["extractor_correct"] == 5
    assert stats["items_with_kept_completion"] == 2


def test_hybrid_reward_pays_process_only_when_correct() -> None:
    item = {"group": "math", "target": "5"}
    traced = "2 + 3 = 5\nFinal Answer: 5"
    bare = "Final Answer: 5"
    wrong_traced = "2 + 2 = 4\nFinal Answer: 4"
    assert hybrid_reward(item, traced, extractor=_extractor) == 1.1
    assert hybrid_reward(item, bare, extractor=_extractor) == 1.0
    assert hybrid_reward(item, wrong_traced, extractor=_extractor) == 0.0
    assert has_intermediate_work(item, traced) is True
    assert has_intermediate_work(item, bare) is False


def test_hybrid_reward_code_block_counts_as_work() -> None:
    item = {"group": "code", "target": "def f():\n    return 1"}
    completion = "```python\ndef f():\n    return 1\n```"
    # Fenced text does not equal the bare target, so no outcome reward fires.
    assert hybrid_reward(item, completion, extractor=_extractor) == 0.0
    assert has_intermediate_work(item, completion) is True


def test_train_synth_sft_uses_cuda_manual_seed_all() -> None:
    from pathlib import Path

    source = (
        Path(__file__).resolve().parent.parent / "scripts" / "train_synth_sft.py"
    ).read_text(encoding="utf-8")
    assert "torch.manual_seed_all(" not in source
    assert "torch.cuda.manual_seed_all(" in source


def test_chunk_generations_groups_batches() -> None:
    import pytest
    from scripts.generate_synth_self import chunk_generations

    grouped = chunk_generations(
        ["a1", "a2", "b1", "b2"], batch_len=2, samples_per_item=2
    )
    assert grouped == [["a1", "a2"], ["b1", "b2"]]
    with pytest.raises(RuntimeError, match="Expected 4 generations"):
        chunk_generations(["only_one"], batch_len=2, samples_per_item=2)
