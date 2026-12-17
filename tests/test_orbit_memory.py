"""Tests for Orbit-Memory (Phase 2 / Stage 3) models, memory index, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kestrel.knowledge_store import Chunk
from kestrel.orbit_core import OrbitConfig
from kestrel.orbit_memory import (
    VARIANTS,
    FastMemoryIndex,
    build_orbit_memory_model,
    build_synthetic_fact_dataset,
    effective_eval_flops_per_token,
    fact_answer_match,
    variant_memory_accounting,
)


def test_synthetic_fact_dataset_disjoint_and_deterministic() -> None:
    seen_a, unseen_a = build_synthetic_fact_dataset(seed=7, n_seen=30, n_unseen=15)
    seen_b, unseen_b = build_synthetic_fact_dataset(seed=7, n_seen=30, n_unseen=15)
    assert seen_a == seen_b
    assert unseen_a == unseen_b
    assert len(seen_a) == 30
    assert len(unseen_a) == 15
    assert {f.entity for f in seen_a}.isdisjoint({f.entity for f in unseen_a})
    for fact in seen_a + unseen_a:
        assert fact.answer not in fact.question


def test_fact_answer_match_handles_variants() -> None:
    assert fact_answer_match(" Aurelia\nextra", "Aurelia")
    assert fact_answer_match("aurelia.", "Aurelia")
    assert fact_answer_match("Kiran Rao", "Kiran Rao")
    assert not fact_answer_match("Bramford", "Aurelia")
    assert not fact_answer_match("", "Aurelia")


def test_orbit_memory_variants_have_zero_future_token_leakage() -> None:
    torch = pytest.importorskip("torch")

    cfg = OrbitConfig(
        vocab=64,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=8,
        loop_count=2,
    )
    x1 = torch.randint(0, cfg.vocab, (1, 8))
    x2 = x1.clone()
    x2[0, 1] = (x2[0, 1] + 1) % cfg.vocab
    mem = torch.randint(0, cfg.vocab, (1, 6))

    for variant in VARIANTS:
        model = build_orbit_memory_model(cfg, variant)
        for train_mode in (True, False):
            model.train(train_mode)
            torch.manual_seed(11)
            with torch.no_grad():
                out1, _ = model(x1, mem_idx=mem)
                torch.manual_seed(11)
                out2, _ = model(x2, mem_idx=mem)
            diff = (out1[0, 0] - out2[0, 0]).abs().max().item()
            assert (
                diff == 0.0
            ), f"{variant} (train={train_mode}) leaked future token into pos 0: {diff}"


def test_orbit_memory_early_exit_saves_loops_and_skips_sparse_memory() -> None:
    torch = pytest.importorskip("torch")

    cfg = OrbitConfig(
        vocab=32,
        d_model=16,
        n_layers_total=6,
        n_heads=2,
        d_ff=32,
        max_seq=8,
        loop_count=4,
    )
    model = build_orbit_memory_model(
        cfg, "Orbit_Memory", halt_threshold=0.90, mem_threshold=0.50
    )
    with torch.no_grad():
        # Confident early exit (>0.95 after loop 1) and quiet memory gate (<0.1).
        model.halt_gate.weight.zero_()
        model.halt_gate.bias.fill_(4.0)
        model.mem_gate.weight.zero_()
        model.mem_gate.bias.fill_(-4.0)

    model.eval()
    x = torch.randint(0, cfg.vocab, (2, 6))
    mem = torch.randint(0, cfg.vocab, (2, 4))
    with torch.no_grad():
        _, stats = model(x, mem_idx=mem)
    assert stats["eval_executed_loops"] == pytest.approx(1.0)
    assert stats["eval_mem_rate"] == pytest.approx(0.0)
    flops_early = effective_eval_flops_per_token(
        cfg,
        "Orbit_Memory",
        executed_loops=stats["eval_executed_loops"],
        mem_rate=stats["eval_mem_rate"],
    )
    flops_full_o2 = effective_eval_flops_per_token(
        cfg, "O2", executed_loops=4.0, mem_rate=0.0
    )
    assert flops_early < flops_full_o2


def test_fast_memory_index_persists_knowledge_store_and_retrieves_fact(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    seen, unseen = build_synthetic_fact_dataset(seed=3, n_seen=4, n_unseen=2)
    chunks = [Chunk(f.fact_id, f.fact_text, f.split) for f in seen + unseen]
    tok_ids = [[idx + 1, idx + 2, idx + 3] for idx in range(len(chunks))]
    index = FastMemoryIndex(tmp_path / "store", chunks, tok_ids, mem_len=5, pad_id=0)
    assert index.store.disk_bytes > 0
    target_idx = len(seen)
    res = index.lookup_token_ids([unseen[0].question])
    assert res == [[target_idx + 1, target_idx + 2, target_idx + 3, 0, 0]]


def test_fast_memory_index_handles_punctuation_and_stopwords(
    tmp_path: Path,
) -> None:
    seen, unseen = build_synthetic_fact_dataset(seed=19, n_seen=120, n_unseen=60)
    all_facts = seen + unseen
    chunks = [Chunk(f.fact_id, f.fact_text, f.split) for f in all_facts]
    tok_ids = [[idx + 10] for idx in range(len(chunks))]
    index = FastMemoryIndex(tmp_path / "bm25_store", chunks, tok_ids, mem_len=2)
    hits = index.lookup_token_ids([f.question for f in unseen])
    correct = sum(1 for i, got in enumerate(hits) if got == [len(seen) + i + 10, 0])
    assert correct == len(unseen)


def test_variant_memory_accounting_orders_arms_cleanly() -> None:
    cfg = OrbitConfig(
        vocab=32768, d_model=512, d_ff=2048, n_layers_total=12, n_heads=8, loop_count=4
    )
    o2 = variant_memory_accounting(cfg, "O2")
    b1 = variant_memory_accounting(cfg, "B1_retrieval")
    om = variant_memory_accounting(cfg, "Orbit_Memory")
    assert o2["memory_adapter_params"] == 0
    assert b1["unique_blocks"] == 9
    assert om["unique_blocks"] == 9
    assert o2["unique_params"] < b1["unique_params"] < om["unique_params"]


def test_train_orbit_memory_rejects_locked_paths(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from scripts.train_orbit_memory import run_orbit_memory_experiment

    with pytest.raises(ValueError, match="locked"):
        run_orbit_memory_experiment(
            variant="O2",
            train_corpus=tmp_path / "train.jsonl",
            heldout_corpus=tmp_path / "locked.jsonl",
            bpe_tokenizer=tmp_path / "tok.json",
            out_dir=tmp_path / "out",
            steps=1,
        )


def test_train_orbit_memory_end_to_end_cpu_all_arms(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from scripts.train_orbit_memory import run_orbit_memory_experiment

    seen, unseen = build_synthetic_fact_dataset(seed=202, n_seen=6, n_unseen=4)
    tokens_set = {
        "<unk>",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "Registry",
        "fact:",
        "is",
        "headquartered",
        "in",
        "The",
        "lead",
        "director",
        "of",
        "archive",
        "code",
        "for",
        "Question:",
        "Where",
        "Who",
        "What",
        "Answer:",
    }
    for fact in seen + unseen:
        for text in (fact.fact_text, fact.question, fact.answer):
            tokens_set.update(text.split())
    vocab = {"<unk>": 0}
    for word in sorted(tokens_set - {"<unk>"}):
        vocab[word] = len(vocab)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    train_corpus = tmp_path / "train.jsonl"
    held_corpus = tmp_path / "heldout.jsonl"
    prose_line = json.dumps(
        {"text": ("the quick brown fox jumps over the lazy dog " * 8).strip()}
    )
    train_corpus.write_text((prose_line + "\n") * 6, encoding="utf-8")
    held_corpus.write_text((prose_line + "\n") * 3, encoding="utf-8")

    for variant in VARIANTS:
        res = run_orbit_memory_experiment(
            variant=variant,
            train_corpus=train_corpus,
            heldout_corpus=held_corpus,
            bpe_tokenizer=tok_path,
            out_dir=tmp_path / f"out_{variant}",
            steps=2,
            batch_size=2,
            seq_len=32,
            mem_len=12,
            d_model=16,
            d_ff=32,
            n_heads=2,
            n_layers=4,
            loop_count=2,
            n_seen_facts=4,
            n_unseen_facts=2,
            eval_seen_limit=2,
            bf16=False,
            log_every=1,
            ckpt_every=0,
            eval_batches=2,
        )
        assert res["variant"] == variant
        assert res["tokens_seen"] == 128
        assert set(res["eval"].keys()) == {
            "prose_heldout",
            "seen_facts_qa",
            "unseen_facts_qa",
        }
        serialized = json.dumps(res)
        assert "quick brown fox" not in serialized
        assert unseen[0].entity not in serialized


def test_train_orbit_memory_rejects_both_bf16_and_fp16(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from scripts.train_orbit_memory import run_orbit_memory_experiment

    with pytest.raises(ValueError, match="at most one"):
        run_orbit_memory_experiment(
            variant="O2",
            train_corpus=tmp_path / "train.jsonl",
            heldout_corpus=tmp_path / "heldout.jsonl",
            bpe_tokenizer=tmp_path / "tok.json",
            out_dir=tmp_path / "out",
            bf16=True,
            fp16=True,
            steps=1,
        )
