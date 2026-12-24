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
    build_reasoning_eval_suite,
    build_reasoning_examples,
    build_starter_chat_sft_examples,
    build_synthetic_fact_dataset,
    build_synthetic_sft_examples,
    compute_loss_gated_halt_loss,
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


def test_reasoning_curriculum_and_eval_suite_are_deterministic_and_disjoint() -> None:
    tr_a = build_reasoning_examples(seed=101, count=40, deep_fraction=0.5)
    tr_b = build_reasoning_examples(seed=101, count=40, deep_fraction=0.5)
    assert tr_a == tr_b
    assert sum(1 for r in tr_a if r["difficulty"] == "shallow") == 20
    assert sum(1 for r in tr_a if r["difficulty"] == "deep") == 20
    assert all(r["prompt"] and r["response"].isdigit() for r in tr_a)

    ev = build_reasoning_eval_suite(seed=202, n_shallow=12, n_deep=12)
    assert len(ev) == 24
    assert sum(1 for x in ev if x.difficulty == "shallow") == 12
    assert sum(1 for x in ev if x.difficulty == "deep") == 12
    assert all(x.expected_answer.isdigit() for x in ev)
    # Eval-only wording avoids train-only nouns ("jar", "crate", "alpha").
    ev_text = " ".join(x.question for x in ev)
    assert (
        " jar " not in ev_text and " crate " not in ev_text and "alpha" not in ev_text
    )

    with pytest.raises(ValueError, match="non-negative"):
        build_reasoning_examples(count=-1)
    with pytest.raises(ValueError, match="deep_fraction"):
        build_reasoning_examples(count=4, deep_fraction=1.5)
    with pytest.raises(ValueError, match="at least one item"):
        build_reasoning_eval_suite(n_shallow=0, n_deep=0)


def test_compute_loss_gated_halt_loss_rewards_future_improvement() -> None:
    torch = pytest.importorskip("torch")
    # Batch of 2 items, seq_len=3, 3 loops:
    # - item 0 (hard): non-monotone drop L=[2.0, 2.0, 0.2] -> should CONTINUE at k=0 and k=1
    # - item 1 (easy): flat L=[0.1, 0.099, 0.098] -> should HALT at k=0 and k=1
    step_losses = torch.tensor(
        [
            [[2.0, 2.0, 2.0], [0.1, 0.1, 0.1]],
            [[2.0, 2.0, 2.0], [0.099, 0.099, 0.099]],
            [[0.2, 0.2, 0.2], [0.098, 0.098, 0.098]],
        ],
        dtype=torch.float32,
    )
    # Mask first 2 positions as prompt, last position as target.
    valid_mask = torch.tensor([[False, False, True], [False, False, True]])
    # Logits matching ground truth (negative => continue, positive => halt).
    good_logits = [
        torch.tensor([[[-3.0], [-3.0], [-3.0]], [[3.0], [3.0], [3.0]]]),
        torch.tensor([[[-3.0], [-3.0], [-3.0]], [[3.0], [3.0], [3.0]]]),
    ]
    bad_logits = [-t for t in good_logits]

    good_loss, mean_drop, cont_rate = compute_loss_gated_halt_loss(
        good_logits,
        step_losses,
        valid_mask,
        loss_eps=0.02,
        continue_weight=1.0,
        prompt_halt_weight=0.5,
    )
    bad_loss, _, _ = compute_loss_gated_halt_loss(
        bad_logits,
        step_losses,
        valid_mask,
        loss_eps=0.02,
        continue_weight=1.0,
        prompt_halt_weight=0.5,
    )
    assert torch.isfinite(good_loss)
    assert float(good_loss.item()) < float(bad_loss.item())
    assert abs(float(cont_rate.item()) - 0.5) < 1e-5
    assert float(mean_drop.item()) > 0.5


def test_loss_gated_model_compat_and_sft_reasoning_end_to_end(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from scripts.sft_orbit_memory import run_orbit_memory_sft

    tok_path, vocab_size = _make_tiny_word_tokenizer(tmp_path)
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=16,
        n_layers_total=5,
        n_heads=2,
        d_ff=32,
        max_seq=48,
        loop_count=3,
    )
    linear_model = build_orbit_memory_model(cfg, "Orbit_Memory", halt_mode="linear")
    lg_model = build_orbit_memory_model(
        cfg,
        "Orbit_Memory",
        halt_mode="loss_gated",
        halt_loss_eps=0.01,
        continue_weight=2.0,
        prompt_halt_weight=0.5,
        deep_loop_prob=0.5,
    )
    assert set(linear_model.state_dict().keys()) == set(lg_model.state_dict().keys())
    lg_model.load_state_dict(linear_model.state_dict(), strict=True)

    # Verify loss_gated forward populates finite halt_loss and trains halt_gate.
    xs = torch.randint(0, vocab_size, (2, 10))
    ys = torch.full((2, 10), -100, dtype=torch.long)
    ys[:, -3:] = torch.randint(0, vocab_size, (2, 3))
    mem = torch.randint(0, vocab_size, (2, 4))
    lg_model.train()
    logits, stats = lg_model(xs, mem_idx=mem, targets=ys)
    assert logits.shape == (2, 10, vocab_size)
    assert torch.isfinite(stats["halt_loss"])
    assert float(stats["loop_reg"].item()) == 0.0
    (logits.float().mean() + stats["halt_loss"]).backward()
    assert lg_model.halt_gate.bias.grad is not None

    lg_model.eval()
    with torch.inference_mode():
        _, ev_stats = lg_model(xs, mem_idx=mem)
    assert ev_stats["eval_token_loops"].shape == (2, 10)

    # End-to-end SFT with halt_mode='loss_gated' + reasoning curriculum + eval.
    ckpt_path = tmp_path / "ckpt_lg_base.pt"
    torch.save(
        {
            "step": 5,
            "model": {k: v.clone() for k, v in linear_model.state_dict().items()},
            "config": {
                "variant": "Orbit_Memory",
                "vocab": vocab_size,
                "d_model": 16,
                "d_ff": 32,
                "n_layers": 5,
                "loop_count": 3,
                "seq_len": 48,
            },
        },
        ckpt_path,
    )
    summary = run_orbit_memory_sft(
        ckpt_path=ckpt_path,
        bpe_tokenizer=tok_path,
        out_dir=tmp_path / "sft_lg",
        steps=4,
        batch_size=2,
        seq_len=40,
        mem_len=6,
        halt_mode="loss_gated",
        halt_loss_eps=0.01,
        halt_bce_weight=0.5,
        continue_weight=2.0,
        prompt_halt_weight=0.5,
        deep_loop_prob=0.5,
        synthetic_facts=0,
        synthetic_abstentions=0,
        reasoning_items=12,
        eval_reasoning=True,
        n_reasoning_eval=3,
        log_every=2,
    )
    assert summary["config"]["halt_mode"] == "loss_gated"
    assert summary["config"]["reasoning_items"] == 12
    assert "halt_loss" in summary["history"][-1]
    assert summary["reasoning_before"]["overall"]["items"] == 6
    assert summary["reasoning_after"]["overall"]["items"] == 6
    assert "deep_minus_shallow_loops" in summary["reasoning_after"]
    assert "deep_minus_shallow_target_loops" in summary["reasoning_after"]
    ov_r = summary["reasoning_after"]["overall"]
    lo_r, hi_r = ov_r["wilson_ci_95_pct"]
    assert 0.0 <= lo_r <= ov_r["accuracy_pct"] <= hi_r <= 100.0
    assert summary["config"]["halt_norm"] is True

    with pytest.raises(ValueError, match="halt_mode"):
        build_orbit_memory_model(cfg, "Orbit_Memory", halt_mode="bogus")


def test_sample_mixed_batch_reasoning_uses_neutral_memory_and_validates(
    tmp_path: Path,
) -> None:
    import random

    torch = pytest.importorskip("torch")
    from scripts.train_orbit_memory import _sample_mixed_batch

    chunks = [Chunk(chunk_id="c0", text="prose token sample", source="corpus")]
    idx = FastMemoryIndex(
        store_dir=tmp_path / "mix_store",
        chunks=chunks,
        chunk_token_ids=[[5, 6, 7]],
        mem_len=6,
        build_store=False,
    )
    reasoning_pool = [([1, 2, 3, 0, 0, 0], [-100, -100, 3, 4, -100, -100])]
    tok = type("Tok", (), {"decode": lambda self, ids: "prose token"})()
    xs, ys, mem = _sample_mixed_batch(
        corpus_tokens=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        seen_facts=[],
        tokenizer=tok,
        mem_index=idx,
        batch_size=3,
        seq_len=6,
        fact_fraction=0.0,
        rng=random.Random(7),
        device="cpu",
        reasoning_pool=reasoning_pool,
        reasoning_fraction=1.0,
    )
    assert xs.shape == (3, 6) and ys.shape == (3, 6) and mem.shape == (3, 6)
    assert torch.equal(mem, torch.zeros((3, 6), dtype=torch.long))
    assert (ys[:, 0] == -100).all()

    # Check end-to-end validation rejects invalid fraction sum.
    from scripts.train_orbit_memory import run_orbit_memory_experiment

    dummy = tmp_path / "d.txt"
    dummy.write_text("hello world\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fact_fraction \\+ reasoning_fraction"):
        run_orbit_memory_experiment(
            variant="Orbit_Memory",
            train_corpus=dummy,
            heldout_corpus=dummy,
            bpe_tokenizer=dummy,
            out_dir=tmp_path / "out",
            fact_fraction=0.6,
            reasoning_fraction=0.5,
        )


def test_fixed_halt_mode_disables_act_freezes_halt_gate_and_reloads(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from scripts.eval_orbit_memory import load_orbit_memory_checkpoint

    cfg = OrbitConfig(
        vocab=24,
        d_model=16,
        d_ff=32,
        n_layers_total=4,
        n_heads=2,
        max_seq=16,
        loop_count=2,
    )
    linear = build_orbit_memory_model(cfg, "Orbit_Memory", halt_mode="linear")
    fixed = build_orbit_memory_model(cfg, "Orbit_Memory", halt_mode="fixed")

    # Preserve exact state_dict compatibility across modes while freezing halt_gate.
    assert set(fixed.state_dict().keys()) == set(linear.state_dict().keys())
    assert all(not p.requires_grad for p in fixed.halt_gate.parameters())

    # Force halt_gate bias huge: ACT would halt at loop 1, fixed must run all 2 loops.
    torch.nn.init.constant_(fixed.halt_gate.bias, 100.0)
    idx = torch.randint(0, cfg.vocab, (2, 6))
    mem = torch.randint(0, cfg.vocab, (2, 4))
    tgt = idx.clone()

    fixed.train()
    logits_tr, stats_tr = fixed(idx, mem_idx=mem, targets=tgt)
    assert logits_tr.shape == (2, 6, cfg.vocab)
    assert stats_tr["eval_executed_loops"] == 2.0
    assert float(stats_tr["mean_loops"].item()) == 2.0
    assert float(stats_tr["loop_reg"].item()) == 0.0
    assert float(stats_tr["halt_loss"].item()) == 0.0
    assert float(stats_tr["mem_reg"].item()) > 0.0
    loss = logits_tr.float().mean()
    loss.backward()
    assert all(p.grad is None for p in fixed.halt_gate.parameters())

    fixed.eval()
    with torch.no_grad():
        _, stats_ev = fixed(idx, mem_idx=mem)
    assert stats_ev["eval_executed_loops"] == 2.0
    assert torch.all(stats_ev["eval_token_loops"] == 2.0)

    # Checkpoint reload must preserve halt_mode='fixed' instead of defaulting to linear.
    tok = Tokenizer(
        WordLevel(vocab={f"t{i}": i for i in range(cfg.vocab)}, unk_token="t0")
    )
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    ckpt_path = tmp_path / "fixed.pt"
    torch.save(
        {
            "step": 3,
            "model": fixed.state_dict(),
            "config": {
                "variant": "Orbit_Memory",
                "vocab": cfg.vocab,
                "d_model": cfg.d_model,
                "d_ff": cfg.d_ff,
                "n_layers": cfg.n_layers_total,
                "n_heads": cfg.n_heads,
                "loop_count": cfg.loop_count,
                "seq_len": cfg.max_seq,
                "halt_mode": "fixed",
                "halt_norm": False,
            },
        },
        ckpt_path,
    )
    reloaded, _, _, eff_var, step, _, _ = load_orbit_memory_checkpoint(
        ckpt_path=ckpt_path, tokenizer_path=tok_path
    )
    assert eff_var == "Orbit_Memory" and step == 3
    assert reloaded.halt_mode == "fixed"
    assert all(not p.requires_grad for p in reloaded.halt_gate.parameters())
    dev = next(reloaded.parameters()).device
    with torch.no_grad():
        _, stats_rl = reloaded(idx.to(dev), mem_idx=mem.to(dev))
    assert stats_rl["eval_executed_loops"] == 2.0


def test_modern_backbone_accounting_forward_backward_and_reload(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from kestrel.orbit_memory import variant_memory_accounting
    from scripts.eval_orbit_memory import load_orbit_memory_checkpoint
    from scripts.train_orbit_memory import _validate_resume_checkpoint

    cfg = OrbitConfig(
        vocab=32,
        d_model=32,
        d_ff=48,
        n_layers_total=6,
        n_heads=4,
        max_seq=16,
        loop_count=2,
    )
    for variant in ("O2", "B1_retrieval", "Orbit_Memory"):
        model = build_orbit_memory_model(
            cfg,
            variant,
            arch="modern",
            n_kv_heads=2,
            halt_mode="fixed" if variant == "Orbit_Memory" else "linear",
        )
        assert model.pos is None
        assert model.arch == "modern"
        assert model.n_kv_heads == 2
        assert "pos.weight" not in model.state_dict()
        acct = variant_memory_accounting(cfg, variant, arch="modern", n_kv_heads=2)
        actual_params = sum(p.numel() for p in model.parameters())
        assert acct["unique_params"] == actual_params

        idx = torch.randint(0, cfg.vocab, (2, 10))
        mem = torch.randint(0, cfg.vocab, (2, 4))
        model.train()
        logits, stats = model(idx, mem_idx=None if variant == "O2" else mem)
        assert logits.shape == (2, 10, cfg.vocab)
        logits.float().mean().backward()
        assert stats["eval_executed_loops"] == (
            0.0 if variant == "B1_retrieval" else 2.0
        )

    # RoPE must handle sequences longer than max_seq without a pos.weight ceiling.
    b1_mod = build_orbit_memory_model(cfg, "B1_retrieval", arch="modern", n_kv_heads=2)
    b1_mod.eval()
    with torch.no_grad():
        long_idx = torch.randint(0, cfg.vocab, (1, 20))
        long_mem = torch.randint(0, cfg.vocab, (1, 4))
        long_logits, _ = b1_mod(long_idx, mem_idx=long_mem)
        assert long_logits.shape == (1, 20, cfg.vocab)

    # Fail loud on invalid arch / GQA settings.
    with pytest.raises(ValueError, match="arch"):
        build_orbit_memory_model(cfg, "B1_retrieval", arch="bogus")
    with pytest.raises(ValueError, match="n_kv_heads"):
        build_orbit_memory_model(cfg, "B1_retrieval", arch="modern", n_kv_heads=3)
    with pytest.raises(ValueError, match="requires arch='modern'"):
        build_orbit_memory_model(cfg, "B1_retrieval", arch="legacy", n_kv_heads=2)

    # Checkpoint reload preserves arch='modern' and n_kv_heads=2.
    tok = Tokenizer(
        WordLevel(vocab={f"t{i}": i for i in range(cfg.vocab)}, unk_token="t0")
    )
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    ckpt_path = tmp_path / "modern_b1.pt"
    ckpt = {
        "step": 2,
        "model": b1_mod.state_dict(),
        "config": {
            "variant": "B1_retrieval",
            "vocab": cfg.vocab,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "n_layers": cfg.n_layers_total,
            "n_heads": cfg.n_heads,
            "loop_count": cfg.loop_count,
            "seq_len": cfg.max_seq,
            "arch": "modern",
            "n_kv_heads": 2,
            "rope_theta": 10000.0,
        },
    }
    torch.save(ckpt, ckpt_path)
    reloaded, _, _, eff_var, step, _, _ = load_orbit_memory_checkpoint(
        ckpt_path=ckpt_path, tokenizer_path=tok_path
    )
    assert eff_var == "B1_retrieval" and step == 2
    assert reloaded.arch == "modern" and reloaded.n_kv_heads == 2

    with pytest.raises(ValueError, match="mismatch on arch"):
        _validate_resume_checkpoint(
            ckpt, ckpt_path, variant="B1_retrieval", cfg=cfg, arch="legacy"
        )
    with pytest.raises(ValueError, match="mismatch on n_kv_heads"):
        _validate_resume_checkpoint(
            ckpt,
            ckpt_path,
            variant="B1_retrieval",
            cfg=cfg,
            arch="modern",
            n_kv_heads=4,
        )


def test_sft_preserves_modern_backbone_config_and_reloads(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from scripts.eval_orbit_memory import load_orbit_memory_checkpoint
    from scripts.sft_orbit_memory import run_orbit_memory_sft

    cfg = OrbitConfig(
        vocab=32,
        d_model=32,
        d_ff=48,
        n_layers_total=6,
        n_heads=4,
        max_seq=16,
        loop_count=2,
    )
    model = build_orbit_memory_model(
        cfg,
        "B1_retrieval",
        arch="modern",
        n_kv_heads=2,
        rope_theta=50000.0,
    )
    tok = Tokenizer(
        WordLevel(vocab={f"t{i}": i for i in range(cfg.vocab)}, unk_token="t0")
    )
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    base_ckpt = tmp_path / "modern_base.pt"
    torch.save(
        {
            "step": 4,
            "model": model.state_dict(),
            "config": {
                "variant": "B1_retrieval",
                "vocab": cfg.vocab,
                "d_model": cfg.d_model,
                "d_ff": cfg.d_ff,
                "n_layers": cfg.n_layers_total,
                "n_heads": cfg.n_heads,
                "loop_count": cfg.loop_count,
                "seq_len": cfg.max_seq,
                "arch": "modern",
                "n_kv_heads": 2,
                "rope_theta": 50000.0,
            },
        },
        base_ckpt,
    )

    out_dir = tmp_path / "sft_out"
    summary = run_orbit_memory_sft(
        ckpt_path=base_ckpt,
        bpe_tokenizer=tok_path,
        out_dir=out_dir,
        steps=1,
        batch_size=1,
        seq_len=16,
        mem_len=4,
        synthetic_facts=2,
        synthetic_abstentions=1,
        log_every=1,
    )
    assert summary["config"]["arch"] == "modern"
    assert summary["config"]["n_kv_heads"] == 2
    assert summary["config"]["rope_theta"] == 50000.0

    reloaded, _, _, eff_var, step, _, _ = load_orbit_memory_checkpoint(
        ckpt_path=out_dir / "ckpt_sft.pt",
        tokenizer_path=tok_path,
    )
    assert eff_var == "B1_retrieval"
    assert step == 5
    assert reloaded.arch == "modern"
    assert reloaded.n_kv_heads == 2
    assert reloaded.rope_theta == 50000.0
