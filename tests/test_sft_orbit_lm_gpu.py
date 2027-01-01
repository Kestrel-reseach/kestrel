"""Offline unit tests for scripts/sft_orbit_lm_gpu.py (LoRA identity, merge, SFT E2E)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch = pytest.importorskip("torch")
tokenizers = pytest.importorskip("tokenizers")

from kestrel.orbit_lm_gpu import build_modern_lm_model, build_preset_config  # noqa: E402
from scripts.eval_orbit_lm_gpu import load_orbit_lm_checkpoint  # noqa: E402
from scripts.sft_orbit_lm_gpu import (  # noqa: E402
    export_merged_state_dict,
    inject_lora_adapters,
    run_sft_lm_gpu,
)
from scripts.train_orbit_lm_gpu import run_gpu_training  # noqa: E402


def _build_tiny_char_tokenizer(path: Path, vocab_size: int = 256) -> Path:
    chars = (
        "\n !\"#$%&'()*+,-./0123456789:;<=>?@"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`"
        "abcdefghijklmnopqrstuvwxyz{|}~"
    )
    vocab = {ch: idx for idx, ch in enumerate(chars)}
    for idx in range(len(chars), vocab_size):
        vocab[f"t{idx}"] = idx
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token=" "))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split("", behavior="isolated")
    tok.save(str(path))
    return path


def _make_base_ckpt(tmp_path: Path, *, loop_count: int = 2) -> tuple[Path, Path]:
    data = tmp_path / "train.bin"
    rng = np.random.default_rng(5)
    data.write_bytes(rng.integers(0, 256, size=1000, dtype=np.uint16).tobytes())
    out_dir = tmp_path / f"base_l{loop_count}"
    run_gpu_training(
        preset="tiny",
        loop_count=loop_count,
        max_seq=192,
        rope_theta=10000.0,
        train_bins=[data],
        heldout_specs=[],
        out_dir=out_dir,
        steps=2,
        batch_size=2,
        grad_accum=1,
        learning_rate=1e-3,
        min_lr_ratio=0.1,
        warmup_steps=1,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=9,
        dtype_name="fp32",
        grad_checkpoint=False,
        adamw8bit=False,
        use_compile=False,
        log_every=1,
        eval_every=0,
        eval_batches=1,
        ckpt_every=0,
        warmup_bench_steps=1,
        peak_tflops=None,
        resume_path=None,
    )
    return out_dir / "ckpt_final.pt", data


def test_lora_zero_init_identity_and_exact_merge_parity() -> None:
    cfg = build_preset_config("tiny", loop_count=2, max_seq=64)
    torch.manual_seed(0)
    model = build_modern_lm_model(cfg).eval()
    ref_keys = set(model.state_dict().keys())
    x = torch.randint(0, cfg.vocab, (2, 16))
    with torch.no_grad():
        logits_before, _ = model(x)

    wrapped, trainable = inject_lora_adapters(model, rank=4, alpha=8.0)
    assert wrapped == cfg.unique_blocks * 7
    assert 0 < trainable < sum(p.numel() for p in model.parameters())

    # Zero-initialized B must preserve exact base forward logits before training.
    with torch.no_grad():
        logits_lora_init, _ = model(x)
    assert torch.allclose(logits_before, logits_lora_init, atol=1e-6)

    # Perturb LoRA B and verify merged standard model reproduces exact LoRA logits.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("lora_b"):
                p.normal_(0.0, 0.05)
        logits_lora_trained, _ = model(x)

    merged_sd = export_merged_state_dict(model)
    assert set(merged_sd.keys()) == ref_keys
    merged_model = build_modern_lm_model(cfg).eval()
    merged_model.load_state_dict(merged_sd)
    with torch.no_grad():
        logits_merged, _ = merged_model(x)
    assert torch.allclose(logits_lora_trained, logits_merged, atol=1e-5)

    # Invalid LoRA rank must fail closed.
    with pytest.raises(ValueError, match="lora_rank"):
        inject_lora_adapters(merged_model, rank=0, alpha=8.0)


def test_sft_lora_end_to_end_reloads_in_evaluator_and_guards(tmp_path: Path) -> None:
    tok_path = _build_tiny_char_tokenizer(tmp_path / "tok.json", vocab_size=256)
    base_ckpt, corpus = _make_base_ckpt(tmp_path, loop_count=2)

    out_sft = tmp_path / "sft_out"
    summary = run_sft_lm_gpu(
        ckpt_path=base_ckpt,
        tokenizer_path=tok_path,
        out_dir=out_sft,
        corpus_path=corpus,
        sft_jsonl=None,
        steps=3,
        batch_size=2,
        grad_accum=1,
        train_seq_len=160,
        learning_rate=5e-4,
        min_lr_ratio=0.1,
        warmup_steps=1,
        weight_decay=0.01,
        grad_clip=1.0,
        prose_fraction=0.25,
        synthetic_facts=8,
        synthetic_abstentions=4,
        starter_chat_items=6,
        reasoning_items=10,
        reasoning_deep_fraction=0.4,
        abstention_answer="Unknown",
        lora_rank=4,
        lora_alpha=8.0,
        full_ft=False,
        fp16=False,
        bf16=False,
        cpu=True,
        seed=42,
        log_every=1,
    )
    assert summary["lora_wrapped_layers"] == 3 * 7
    assert summary["trainable_params"] < summary["unique_params"]
    assert summary["dataset_counts"]["encoded_total"] > 0
    assert (out_sft / "ckpt_sft.pt").is_file()
    assert (out_sft / "sft_summary.json").is_file()
    meta = json.loads((out_sft / "ckpt_sft_meta.json").read_text(encoding="utf-8"))
    assert meta["ckpt_sha256"] == summary["checkpoint"]["ckpt_sha256"]

    # Standard evaluator must load merged SFT checkpoint with zero changes.
    model, _, cfg, _, _, _, _ = load_orbit_lm_checkpoint(
        ckpt_path=out_sft / "ckpt_sft.pt", tokenizer_path=tok_path, cpu=True
    )
    assert cfg.arm_name == "Orbit_fixed_L2"
    assert model is not None

    # Locked path must fail closed.
    locked = tmp_path / "locked.jsonl"
    locked.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_sft_lm_gpu(
            ckpt_path=base_ckpt,
            tokenizer_path=tok_path,
            out_dir=tmp_path / "bad",
            corpus_path=None,
            sft_jsonl=locked,
            steps=1,
            batch_size=1,
            grad_accum=1,
            train_seq_len=64,
            learning_rate=1e-4,
            min_lr_ratio=0.1,
            warmup_steps=0,
            weight_decay=0.0,
            grad_clip=1.0,
            prose_fraction=0.0,
            synthetic_facts=2,
            synthetic_abstentions=0,
            starter_chat_items=0,
            reasoning_items=0,
            reasoning_deep_fraction=0.0,
            abstention_answer="Unknown",
            lora_rank=4,
            lora_alpha=8.0,
            full_ft=False,
            fp16=False,
            bf16=False,
            cpu=True,
            seed=1,
            log_every=1,
        )
