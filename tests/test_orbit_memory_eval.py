"""Tests for scripts/eval_orbit_memory.py (probes scoring, telemetry, and RAG chat)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kestrel.knowledge_store import Chunk
from kestrel.orbit_core import OrbitConfig
from kestrel.orbit_memory import (
    FastMemoryIndex,
    _tokenize_bm25,
    build_hard_rag_suite,
    build_orbit_memory_model,
    build_starter_chat_sft_examples,
    build_synthetic_fact_dataset,
    build_synthetic_sft_examples,
    encode_sft_pair,
    load_sft_records,
)


def _make_tiny_word_tokenizer(tmp_path: Path) -> tuple[Path, int]:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "<unk>": 0,
        "Compute": 1,
        "Answer:": 2,
        "42": 3,
        "7": 4,
        "x0": 5,
        "=": 6,
        "Where": 7,
        "is": 8,
        "Kestrel": 9,
        "Registry": 10,
        "fact:": 11,
        "Aurelia": 12,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    return tok_path, len(vocab)


def test_load_orbit_memory_checkpoint_validates_shape_and_locked_path(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts.eval_orbit_memory import load_orbit_memory_checkpoint

    tok_path, vocab_size = _make_tiny_word_tokenizer(tmp_path)
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=16,
        loop_count=2,
    )
    model = build_orbit_memory_model(cfg, "Orbit_Memory")
    # Also verify DDP "module." prefix stripping works transparently.
    ddp_sd = {f"module.{k}": v for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "ckpt_final.pt"
    torch.save(
        {
            "step": 25,
            "model": ddp_sd,
            "config": {
                "variant": "Orbit_Memory",
                "vocab": vocab_size,
                "d_model": 16,
                "d_ff": 32,
                "n_layers": 4,
                "loop_count": 2,
                "seq_len": 16,
            },
        },
        ckpt_path,
    )

    with pytest.raises(ValueError, match="locked"):
        load_orbit_memory_checkpoint(
            ckpt_path=tmp_path / "locked" / "ckpt.pt",
            tokenizer_path=tok_path,
        )

    with pytest.raises(ValueError, match="shape mismatch"):
        load_orbit_memory_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=tok_path,
            d_model=32,
        )

    loaded, _, out_cfg, out_variant, ckpt_step, _, _ = load_orbit_memory_checkpoint(
        ckpt_path=ckpt_path,
        tokenizer_path=tok_path,
    )
    assert out_variant == "Orbit_Memory"
    assert ckpt_step == 25
    assert out_cfg.d_model == 16 and out_cfg.n_heads == 2
    assert loaded is not None


def test_eval_orbit_memory_probes_records_telemetry_without_leak(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts.eval_orbit_memory import evaluate_orbit_memory_on_probes

    tok_path, vocab_size = _make_tiny_word_tokenizer(tmp_path)
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=16,
        loop_count=2,
    )
    model = build_orbit_memory_model(cfg, "Orbit_Memory")
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "step": 10,
            "model": model.state_dict(),
            "config": {
                "variant": "Orbit_Memory",
                "vocab": vocab_size,
                "d_model": 16,
                "d_ff": 32,
                "n_layers": 4,
                "loop_count": 2,
                "seq_len": 16,
            },
        },
        ckpt_path,
    )

    probes_path = tmp_path / "probes.jsonl"
    probes_rows = [
        {
            "probe_type": "modular_chain",
            "depth": 2,
            "prompt": "Compute Answer:",
            "target": "42",
        },
        {
            "probe_type": "variable_binding",
            "depth": 8,
            "prompt": "x0 = 7",
            "target": "7",
        },
    ]
    probes_path.write_text(
        "\n".join(json.dumps(r) for r in probes_rows) + "\n", encoding="utf-8"
    )

    res = evaluate_orbit_memory_on_probes(
        ckpt_path=ckpt_path,
        probes_path=probes_path,
        tokenizer_path=tok_path,
        max_new_tokens=3,
    )
    assert res["eval_only"] is True
    assert res["memory_bank_mode"] == "empty"
    assert res["config"]["probes_evaluated"] == 2
    assert set(res["metrics"]["by_depth"].keys()) == {"2", "8"}
    assert set(res["loop_telemetry"]["by_depth"].keys()) == {"2", "8"}
    assert res["loop_telemetry"]["overall"]["mean_executed_loops"] >= 1.0
    serialized = json.dumps(res)
    assert "Compute Answer:" not in serialized
    assert "x0 = 7" not in serialized


def test_generate_orbit_memory_reply_uses_bm25_and_returns_stats(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts.eval_orbit_memory import (
        _prepare_memory_index,
        generate_orbit_memory_reply,
        load_orbit_memory_checkpoint,
    )

    tok_path, vocab_size = _make_tiny_word_tokenizer(tmp_path)
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=16,
        loop_count=2,
    )
    model = build_orbit_memory_model(cfg, "Orbit_Memory")
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "step": 5,
            "model": model.state_dict(),
            "config": {
                "variant": "Orbit_Memory",
                "vocab": vocab_size,
                "d_model": 16,
                "d_ff": 32,
                "n_layers": 4,
                "loop_count": 2,
                "seq_len": 16,
            },
        },
        ckpt_path,
    )
    corpus_path = tmp_path / "facts.jsonl"
    corpus_path.write_text(
        json.dumps({"text": "Registry fact: Kestrel is Aurelia"})
        + "\n"
        + json.dumps({"text": "Compute Answer: 42"})
        + "\n",
        encoding="utf-8",
    )

    loaded, bpe, loaded_cfg, _, _, device, _ = load_orbit_memory_checkpoint(
        ckpt_path=ckpt_path,
        tokenizer_path=tok_path,
    )
    mem_index, bank_mode = _prepare_memory_index(
        tokenizer=bpe, mem_len=8, corpus_path=corpus_path
    )
    assert bank_mode == "in_memory"
    reply = generate_orbit_memory_reply(
        model=loaded,
        tokenizer=bpe,
        cfg=loaded_cfg,
        mem_index=mem_index,
        prompt="Where is Kestrel",
        device=device,
        max_new_tokens=4,
    )
    assert reply["retrieved_chunk_id"] == "corpus_00000"
    assert reply["executed_loops"] >= 1.0
    assert 0.0 <= reply["mem_read_rate"] <= 1.0
    assert reply["generated_tokens"] <= 4


def test_hard_rag_and_sft_builders_are_disjoint_and_deterministic() -> None:
    seen, unseen = build_synthetic_fact_dataset(seed=20260102, n_seen=50, n_unseen=20)
    train_entities = {f.entity for f in seen + unseen}

    bank_a, items_a = build_hard_rag_suite(
        seed=20260301, n_matched=6, n_paraphrase=6, n_abstention=6
    )
    bank_b, items_b = build_hard_rag_suite(
        seed=20260301, n_matched=6, n_paraphrase=6, n_abstention=6
    )
    assert bank_a == bank_b
    assert items_a == items_b

    bank_entities = {f.entity for f in bank_a}
    absent_entities = {
        i.entity for i in items_a if i.slice_name == "missing_abstention"
    }
    assert len(bank_entities) == 12
    assert len(absent_entities) == 6
    assert bank_entities.isdisjoint(absent_entities)
    assert bank_entities.isdisjoint(train_entities)
    assert absent_entities.isdisjoint(train_entities)

    sft_bank, sft_examples = build_synthetic_sft_examples(
        seed=20260401, n_facts=8, n_abstention=4
    )
    sft_entities = {f.entity for f in sft_bank}
    assert sft_entities.isdisjoint(bank_entities)
    assert sft_entities.isdisjoint(absent_entities)
    assert len(sft_examples) == 12

    with pytest.raises(ValueError, match="at least one item"):
        build_hard_rag_suite(n_matched=0, n_paraphrase=0, n_abstention=0)


def test_encode_sft_pair_masks_prompt_and_padding() -> None:
    vocab = {
        "<unk>": 0,
        "Where": 1,
        "is": 2,
        "Kestrel": 3,
        "Aurelia": 4,
        "Unknown": 5,
    }

    def enc(text: str) -> list[int]:
        return [vocab.get(tok, 0) for tok in text.split()]

    xs, ys = encode_sft_pair("Where is Kestrel", "Aurelia", enc, max_seq=8)
    assert len(xs) == 8 and len(ys) == 8
    # Prompt has 3 tokens ("Where is Kestrel"); first 2 positions masked,
    # index 2 predicts "Aurelia" (4), remaining padding is masked.
    assert xs[:4] == [1, 2, 3, 0]
    assert ys[:3] == [-100, -100, 4]
    assert ys[3:] == [-100] * 5

    # With a newline stop token (like BPE), target includes response + stop token.
    def enc_with_nl(text: str) -> list[int]:
        if text == "\n":
            return [6]
        return enc(text)

    xs_nl, ys_nl = encode_sft_pair(
        "Where is Kestrel", "Aurelia", enc_with_nl, max_seq=8
    )
    assert xs_nl[:5] == [1, 2, 3, 4, 0]
    assert ys_nl[:4] == [-100, -100, 4, 6]
    assert ys_nl[4:] == [-100] * 4

    with pytest.raises(ValueError, match="non-empty"):
        encode_sft_pair("   ", "Aurelia", enc, max_seq=8)
    with pytest.raises(ValueError, match="max_seq"):
        encode_sft_pair("Where is Kestrel", "Aurelia", enc, max_seq=3)


def test_load_sft_records_validates_formats_and_locked_path(tmp_path: Path) -> None:
    jsonl = tmp_path / "sft.jsonl"
    rows = [
        {
            "prompt": "Where is Kestrel?",
            "response": "Aurelia",
            "context": "Registry fact: Kestrel is in Aurelia.",
        },
        {
            "messages": [
                {"role": "user", "content": "Who leads Veldoria?"},
                {"role": "assistant", "content": "Unknown"},
            ]
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_sft_records(jsonl)
    assert len(loaded) == 2
    assert loaded[0]["context"] == "Registry fact: Kestrel is in Aurelia."
    assert loaded[1]["prompt"].endswith("Assistant:")
    assert loaded[1]["response"] == "Unknown"

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="messages"):
        load_sft_records(bad)

    with pytest.raises(ValueError, match="locked"):
        load_sft_records(tmp_path / "locked" / "sft.jsonl")


def test_bm25_stopword_filtering_and_starter_chat_examples(tmp_path: Path) -> None:
    filtered = _tokenize_bm25(
        "Which city serves as the headquarters of Beldoria-RP0006?"
    )
    assert "beldoria-rp0006" in filtered
    assert "which" not in filtered and "the" not in filtered and "of" not in filtered
    assert _tokenize_bm25("who is it") == ["who", "is", "it"]

    # Ensure a stopword-heavy prose distractor does not beat the rare entity chunk.
    chunks = [
        Chunk(
            chunk_id="prose_city",
            text="City symbols as the city of the birds and the city council.",
            source="corpus",
        ),
        Chunk(
            chunk_id="hard_para_0006",
            text="Registry fact: Beldoria-RP0006 is headquartered in Aurelia.",
            source="hard_para",
        ),
    ]
    idx = FastMemoryIndex(
        store_dir=tmp_path / "bm25_stop",
        chunks=chunks,
        chunk_token_ids=[[1, 2], [3, 4]],
        mem_len=4,
        build_store=False,
    )
    hit_chunk, _ = idx.lookup(
        ["Which city serves as the headquarters of Beldoria-RP0006?"]
    )[0]
    assert hit_chunk.chunk_id == "hard_para_0006"

    chat = build_starter_chat_sft_examples(seed=9, count=6)
    assert len(chat) == 6
    assert all(row["prompt"] and row["response"] for row in chat)
    with pytest.raises(ValueError, match="non-negative"):
        build_starter_chat_sft_examples(count=-1)


def test_fast_memory_confidence_gate_rejects_misses_and_wrong_entities(
    tmp_path: Path,
) -> None:
    chunks = [
        Chunk(
            chunk_id="fact_rg",
            text="Registry fact: The archive code for Kordoria-RG0002 is 5294.",
            source="hard_matched",
        ),
        Chunk(
            chunk_id="fact_plain",
            text="Orbit architecture uses conditional memory lookup.",
            source="notes",
        ),
    ]
    idx = FastMemoryIndex(
        store_dir=tmp_path / "gate_store",
        chunks=chunks,
        chunk_token_ids=[[7, 8], [9, 10]],
        mem_len=4,
        build_store=False,
    )
    # Empty overlap without gate falls back to chunks[0]; with gate returns miss slot.
    ungated_c, _ = idx.lookup(["completely unrelated question"])[0]
    assert ungated_c.chunk_id == "fact_rg"
    miss_c, miss_ids = idx.lookup(
        ["completely unrelated question"], confidence_gate=True
    )[0]
    assert miss_c.chunk_id == "no_match" and miss_c.source == "miss"
    assert miss_ids == [0, 0, 0, 0]

    # Same-relation identifier mismatch must trigger miss rather than wrong-entity copy.
    id_miss_c, id_miss_ids = idx.lookup(
        ["What is the archive code for Nordoria-RA0005?"], confidence_gate=True
    )[0]
    assert id_miss_c.source == "miss" and id_miss_ids == [0, 0, 0, 0]

    # Matching entity ID and non-ID topic queries still retrieve cleanly.
    id_hit_c, id_hit_ids = idx.lookup(
        ["What is the archive code for Kordoria-RG0002?"], confidence_gate=True
    )[0]
    assert id_hit_c.chunk_id == "fact_rg" and id_hit_ids == [7, 8, 0, 0]
    topic_hit_c, topic_hit_ids = idx.lookup(
        ["How does Orbit conditional memory work?"], confidence_gate=True
    )[0]
    assert topic_hit_c.chunk_id == "fact_plain" and topic_hit_ids == [9, 10, 0, 0]


def test_rag_stress_eval_and_sft_pipeline_end_to_end(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from scripts.eval_orbit_memory import evaluate_orbit_memory_on_rag_stress
    from scripts.sft_orbit_memory import run_orbit_memory_sft

    tok_path, vocab_size = _make_tiny_word_tokenizer(tmp_path)
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=32,
        loop_count=2,
    )
    model = build_orbit_memory_model(cfg, "Orbit_Memory")
    ckpt_path = tmp_path / "ckpt_base.pt"
    base_sd = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "step": 10,
            "model": base_sd,
            "config": {
                "variant": "Orbit_Memory",
                "vocab": vocab_size,
                "d_model": 16,
                "d_ff": 32,
                "n_layers": 4,
                "loop_count": 2,
                "seq_len": 32,
            },
        },
        ckpt_path,
    )

    rag_res = evaluate_orbit_memory_on_rag_stress(
        ckpt_path=ckpt_path,
        tokenizer_path=tok_path,
        n_matched=3,
        n_paraphrase=3,
        n_abstention=3,
        max_new_tokens=3,
        retrieval_gate=True,
    )
    assert rag_res["eval_only"] is True
    assert rag_res["config"]["retrieval_gate"] is True
    assert rag_res["items_evaluated"] == 9
    assert set(rag_res["by_slice"].keys()) == {
        "matched_unseen",
        "paraphrase_unseen",
        "missing_abstention",
    }
    absent_slice = rag_res["by_slice"]["missing_abstention"]
    assert absent_slice["retrieval_misses"] == 3
    assert absent_slice["retrieval_miss_pct"] == 100.0
    assert "distractor_hallucination_pct" in absent_slice
    assert 0.0 <= absent_slice["ci_low_pct"] <= absent_slice["ci_high_pct"] <= 100.0
    assert "retrieval_recall_at_1_pct" in rag_res["by_slice"]["matched_unseen"]
    assert "retrieval_recall_at_1_pct" in rag_res["by_slice"]["paraphrase_unseen"]

    sft_jsonl = tmp_path / "custom_sft.jsonl"
    sft_jsonl.write_text(
        json.dumps(
            {
                "prompt": "Where is Kestrel",
                "response": "Aurelia",
                "context": "Registry fact: Aurelia",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus_path = tmp_path / "prose.txt"
    corpus_path.write_text(
        " ".join(["Where is Kestrel Aurelia 42"] * 40), encoding="utf-8"
    )

    sft_out = tmp_path / "sft_out"
    summary = run_orbit_memory_sft(
        ckpt_path=ckpt_path,
        bpe_tokenizer=tok_path,
        out_dir=sft_out,
        sft_jsonl=sft_jsonl,
        corpus_path=corpus_path,
        steps=4,
        batch_size=2,
        seq_len=24,
        mem_len=8,
        prose_fraction=0.25,
        hard_neg_fraction=0.8,
        synthetic_facts=3,
        synthetic_abstentions=3,
        starter_chat_items=3,
        eval_rag_stress=True,
        n_matched_eval=2,
        n_paraphrase_eval=2,
        n_abstention_eval=2,
        log_every=2,
    )
    assert (sft_out / "ckpt_sft.pt").is_file()
    assert (sft_out / "sft_summary.json").is_file()
    assert summary["rag_stress_before"]["items_evaluated"] == 6
    assert summary["rag_stress_after"]["items_evaluated"] == 6
    assert len(summary["history"]) >= 2
    assert "lr" in summary["history"][-1]
    assert summary["config"]["train_seq_len"] == 24
    assert summary["config"]["starter_chat_items"] == 3

    # Base checkpoint remains untouched.
    reloaded_base = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert reloaded_base["step"] == 10

    with pytest.raises(ValueError, match="locked"):
        run_orbit_memory_sft(
            ckpt_path=ckpt_path,
            bpe_tokenizer=tok_path,
            out_dir=tmp_path / "locked" / "sft",
            steps=1,
        )
