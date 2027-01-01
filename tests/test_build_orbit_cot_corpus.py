"""Offline unit tests for scripts/build_orbit_cot_corpus.py (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_orbit_cot_corpus import (
    VERIFIED_SOURCES,
    SourceSpec,
    contains_excluded_prompt,
    format_source_record,
    is_heldout_doc,
    iter_after_skip,
    load_excluded_prompts,
    mix_token_arrays_shuffled,
    parse_skip_docs,
    parse_source_budget,
    sha256_file,
    validate_source_split,
)


def test_verified_sources_are_train_only_and_permissive() -> None:
    allowed_licenses = {"odc-by", "MIT", "CC-BY-4.0"}
    assert VERIFIED_SOURCES
    for name, spec in VERIFIED_SOURCES.items():
        validate_source_split(spec)
        assert spec.name == name
        assert spec.license in allowed_licenses
        assert spec.url.startswith("https://huggingface.co/datasets/")


def test_validate_source_split_rejects_test_split() -> None:
    bad = SourceSpec(
        name="gsm8k_test",
        repo="openai/gsm8k",
        config="main",
        split="test",
        license="MIT",
        url="https://huggingface.co/datasets/openai/gsm8k",
        date_verified="2026-12-24",
        formatter="qa_gsm8k",
    )
    with pytest.raises(ValueError, match="Refusing non-train split"):
        validate_source_split(bad)


def test_format_source_record_and_pass_filter() -> None:
    gsm = format_source_record(
        VERIFIED_SOURCES["gsm8k_train"],
        {"question": "2+2?", "answer": "2+2=4 #### 4"},
    )
    assert gsm == "Question: 2+2?\nSolution:\n2+2=4 #### 4\n\n"

    opencode_fail = format_source_record(
        VERIFIED_SOURCES["opencode_instruct"],
        {"input": "sort list", "output": "pass", "average_test_score": "0.5"},
    )
    assert opencode_fail is None

    opencode_pass = format_source_record(
        VERIFIED_SOURCES["opencode_instruct"],
        {
            "input": "sort list",
            "output": "return sorted(x)",
            "average_test_score": "1.0",
        },
    )
    assert opencode_pass == "Task: sort list\nSolution:\nreturn sorted(x)\n\n"

    sc2 = format_source_record(
        VERIFIED_SOURCES["sc2_exec_code"],
        {"instruction": "add two", "response": "def add(a,b): return a+b"},
    )
    assert sc2 == "Task: add two\nSolution:\ndef add(a,b): return a+b\n\n"

    assert (
        format_source_record(VERIFIED_SOURCES["finemath_4plus"], {"text": ""}) is None
    )


def test_is_heldout_doc_deterministic_and_bounded() -> None:
    text = "Example math explanation for determinism check."
    first = is_heldout_doc(text, 2.0)
    assert first == is_heldout_doc(text.upper(), 2.0)
    assert is_heldout_doc(text, 0.0) is False
    with pytest.raises(ValueError, match="heldout_pct"):
        is_heldout_doc(text, 100.0)


def test_load_excluded_prompts_rejects_locked_and_filters_overlap(
    tmp_path: Path,
) -> None:
    locked = tmp_path / "locked.jsonl"
    locked.write_text('{"prompt": "secret"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing locked partition"):
        load_excluded_prompts(locked)

    probes = tmp_path / "probes.jsonl"
    probes.write_text(
        json.dumps({"prompt": "Compute (12 + 7) mod 5 step by step"}) + "\n",
        encoding="utf-8",
    )
    excluded = load_excluded_prompts(probes)
    assert contains_excluded_prompt(
        "Here: compute   (12 + 7) mod 5 step by step now", excluded
    )
    assert not contains_excluded_prompt(
        "Unrelated calculus derivative example", excluded
    )


def test_parse_source_budget_validation() -> None:
    assert parse_source_budget("finemath_4plus=55_000_000") == (
        "finemath_4plus",
        55_000_000,
    )
    with pytest.raises(ValueError, match="Unknown source"):
        parse_source_budget("not_a_source=100")
    with pytest.raises(ValueError, match="Expected SOURCE=TOKENS"):
        parse_source_budget("finemath_4plus")


def test_mix_token_arrays_shuffled_preserves_counts_and_is_deterministic(
    tmp_path: Path,
) -> None:
    src_a = tmp_path / "a.bin"
    src_b = tmp_path / "b.bin"
    np.full(256, 11, dtype=np.uint16).tofile(src_a)
    np.full(192, 22, dtype=np.uint16).tofile(src_b)

    out1 = tmp_path / "mix1.bin"
    out2 = tmp_path / "mix2.bin"
    s1 = mix_token_arrays_shuffled(
        {"a": src_a, "b": src_b}, out1, block_size=64, seed=99
    )
    s2 = mix_token_arrays_shuffled(
        {"a": src_a, "b": src_b}, out2, block_size=64, seed=99
    )
    assert s1 == s2
    assert s1["total_tokens"] == 448
    assert s1["tokens_by_source"] == {"a": 256, "b": 192}
    assert out1.read_bytes() == out2.read_bytes()

    mixed = np.fromfile(out1, dtype=np.uint16)
    assert int((mixed == 11).sum()) == 256
    assert int((mixed == 22).sum()) == 192


def test_fineweb_edu_verified_source_spec() -> None:
    spec = VERIFIED_SOURCES["fineweb_edu"]
    assert spec.repo == "HuggingFaceFW/fineweb-edu"
    assert spec.config == "sample-10BT"
    assert spec.split == "train"
    assert spec.license == "odc-by"
    assert spec.formatter == "text"
    assert (
        format_source_record(spec, {"text": "Sample educational prose."})
        == "Sample educational prose.\n\n"
    )


def test_parse_skip_docs_validation() -> None:
    assert parse_skip_docs(None) == {}
    assert parse_skip_docs([]) == {}
    assert parse_skip_docs(["fineweb_edu=0"]) == {"fineweb_edu": 0}
    assert parse_skip_docs(["fineweb_edu=1_000_000", "finemath_4plus=170000"]) == {
        "fineweb_edu": 1_000_000,
        "finemath_4plus": 170_000,
    }

    with pytest.raises(ValueError, match="Expected SOURCE=N"):
        parse_skip_docs(["fineweb_edu"])
    with pytest.raises(ValueError):
        parse_skip_docs(["fineweb_edu=abc"])
    with pytest.raises(ValueError, match="Skip count must be >= 0"):
        parse_skip_docs(["fineweb_edu=-1"])
    with pytest.raises(ValueError, match="Unknown source"):
        parse_skip_docs(["fineweb-edu=10"])
    with pytest.raises(ValueError, match="Duplicate --skip-docs"):
        parse_skip_docs(["fineweb_edu=10", "fineweb_edu=20"])


def test_iter_after_skip_behavior_and_heldout_compat() -> None:
    docs = [{"text": f"Doc {i} unique math sample."} for i in range(6)]
    remaining = list(iter_after_skip(docs, 4))
    assert [d["text"] for d in remaining] == [
        "Doc 4 unique math sample.",
        "Doc 5 unique math sample.",
    ]
    # Verify is_heldout_doc still operates deterministically on remaining docs.
    for row in remaining:
        assert isinstance(is_heldout_doc(row["text"], 2.0), bool)

    class _FakeHFStream:
        def __init__(self, items: list[dict[str, str]]) -> None:
            self._items = items

        def skip(self, n: int) -> list[dict[str, str]]:
            return self._items[n:]

    assert list(iter_after_skip(_FakeHFStream(docs), 4)) == remaining


def test_mix_token_arrays_shuffled_sharded_and_validation(tmp_path: Path) -> None:
    src_a = tmp_path / "a.bin"
    src_b = tmp_path / "b.bin"
    np.full(256, 11, dtype=np.uint16).tofile(src_a)
    np.full(192, 22, dtype=np.uint16).tofile(src_b)

    single_out = tmp_path / "train.bin"
    single_stats = mix_token_arrays_shuffled(
        {"a": src_a, "b": src_b}, single_out, block_size=64, seed=99
    )

    # Sharded with remainder (448 tokens = 200 + 200 + 48).
    train_dir = tmp_path / "train"
    heldout_file = tmp_path / "heldout_a.bin"
    np.full(64, 99, dtype=np.uint16).tofile(heldout_file)

    shard_stats = mix_token_arrays_shuffled(
        {"a": src_a, "b": src_b},
        train_dir,
        block_size=64,
        seed=99,
        max_tokens_per_shard=200,
    )
    assert shard_stats["total_tokens"] == single_stats["total_tokens"] == 448
    shards = shard_stats["shards"]
    assert [s["path"] for s in shards] == [
        "train/shard_0000.bin",
        "train/shard_0001.bin",
        "train/shard_0002.bin",
    ]
    assert [s["tokens"] for s in shards] == [200, 200, 48]

    concat = b""
    for s in shards:
        p = tmp_path / s["path"]
        assert p.is_file()
        assert s["bytes"] == p.stat().st_size
        assert s["sha256"] == sha256_file(p)
        concat += p.read_bytes()
    assert concat == single_out.read_bytes()
    assert sorted(p.name for p in train_dir.glob("*.bin")) == [
        "shard_0000.bin",
        "shard_0001.bin",
        "shard_0002.bin",
    ]

    # Exact multiple (448 tokens = 224 + 224).
    exact_dir = tmp_path / "train_exact"
    exact_stats = mix_token_arrays_shuffled(
        {"a": src_a, "b": src_b},
        exact_dir,
        block_size=64,
        seed=99,
        max_tokens_per_shard=224,
    )
    assert [s["tokens"] for s in exact_stats["shards"]] == [224, 224]

    for bad_val in (0, -10):
        with pytest.raises(ValueError, match="max_tokens_per_shard must be > 0"):
            mix_token_arrays_shuffled(
                {"a": src_a},
                tmp_path / "bad_shards",
                block_size=64,
                max_tokens_per_shard=bad_val,
            )
