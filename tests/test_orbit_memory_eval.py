"""Tests for scripts/eval_orbit_memory.py (probes scoring, telemetry, and RAG chat)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kestrel.orbit_core import OrbitConfig
from kestrel.orbit_memory import build_orbit_memory_model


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
