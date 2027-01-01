"""Offline unit & smoke tests for kestrel/orbit_lm_gpu.py and scripts/train_orbit_lm_gpu.py."""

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

from kestrel.orbit_lm_gpu import (  # noqa: E402
    ShardedBinStream,
    build_modern_lm_model,
    build_preset_config,
    cosine_lr_schedule,
    count_expected_params,
    estimate_flops_per_token,
    load_lm_checkpoint,
    save_lm_checkpoint,
)
from scripts.train_orbit_lm_gpu import run_gpu_training  # noqa: E402


def _write_uint16(path: Path, values: np.ndarray) -> None:
    path.write_bytes(np.asarray(values, dtype=np.uint16).tobytes())


def test_presets_match_exact_expected_params_and_jax() -> None:
    expected = {
        "91m": 88_439_040,
        "350m": 349_234_176,
        "1b": 1_059_153_920,
    }
    for name, want in expected.items():
        cfg1 = build_preset_config(name, loop_count=1)
        cfg2 = build_preset_config(name, loop_count=2)
        assert count_expected_params(cfg1) == want
        assert count_expected_params(cfg2) == want
        assert cfg2.executed_blocks > cfg1.executed_blocks
        assert estimate_flops_per_token(cfg2) > estimate_flops_per_token(cfg1)
        assert cfg1.arm_name == "B1_modern"
        assert cfg2.arm_name == "Orbit_fixed_L2"

    # Cross-check against kestrel.orbit_jax when JAX is available locally.
    orbit_jax = pytest.importorskip("kestrel.orbit_jax")
    for name in ("91m", "350m", "1b"):
        cfg_pt = build_preset_config(name, loop_count=2)
        cfg_jx = orbit_jax.build_preset_config(name, loop_count=2)
        assert count_expected_params(cfg_pt) == orbit_jax.count_expected_params(cfg_jx)
        assert cfg_pt.executed_blocks == cfg_jx.executed_blocks


def test_model_param_count_and_forward_backward_both_arms() -> None:
    for lc in (1, 2):
        cfg = build_preset_config("tiny", loop_count=lc)
        model = build_modern_lm_model(cfg, grad_checkpoint=(lc == 2))
        actual = sum(p.numel() for p in model.parameters())
        assert actual == count_expected_params(cfg)
        x = torch.randint(0, cfg.vocab, (2, 16))
        y = torch.randint(0, cfg.vocab, (2, 16))
        logits, loss = model(x, targets=y)
        assert logits.shape == (2, 16, cfg.vocab)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert model.embed.weight.grad is not None
        assert torch.isfinite(model.embed.weight.grad).all()

    # Over-length sequence must fail closed.
    cfg = build_preset_config("tiny", loop_count=1)
    model = build_modern_lm_model(cfg)
    with pytest.raises(ValueError, match="exceeds model max_seq"):
        model(torch.zeros((1, cfg.max_seq + 1), dtype=torch.long))


def test_sharded_bin_stream_and_fail_closed_guards(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    s0 = np.arange(0, 50, dtype=np.uint16)
    s1 = np.arange(50, 100, dtype=np.uint16)
    _write_uint16(shard_dir / "part_00.bin", s0)
    _write_uint16(shard_dir / "part_01.bin", s1)

    stream = ShardedBinStream([shard_dir], vocab_size=256)
    assert stream.total_tokens == 100
    assert len(stream.paths) == 2

    # Deterministic indexing and cross-shard continuity.
    x1, y1 = stream.get_batch(cursor_idx=2, batch_size=2, seq_len=16)
    x2, y2 = stream.get_batch(cursor_idx=2, batch_size=2, seq_len=16)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert np.array_equal(y1[:, :-1], x1[:, 1:])
    # cursor=2, stride=32 -> start=64; bi=1 starts at 80..96 -> crosses wrap at 100 cleanly.
    x_wrap, y_wrap = stream.get_batch(cursor_idx=3, batch_size=1, seq_len=16)
    assert x_wrap[0, 0] == 48  # (3 * 16) % 100 = 48
    assert x_wrap[0, 1] == 49
    assert x_wrap[0, 2] == 50  # crosses part_00 -> part_01 boundary cleanly
    assert y_wrap[0, 1] == 50

    # Odd byte file must fail closed.
    odd = tmp_path / "odd.bin"
    odd.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Odd byte size"):
        ShardedBinStream([odd], vocab_size=256)

    # Out-of-vocab token ID must fail closed.
    bad_tok = tmp_path / "bad.bin"
    _write_uint16(bad_tok, np.array([1, 2, 300, 4], dtype=np.uint16))
    with pytest.raises(ValueError, match="exceeds vocab_size"):
        ShardedBinStream([bad_tok], vocab_size=256)

    # Locked path must fail closed.
    locked = tmp_path / "locked.bin"
    _write_uint16(locked, np.arange(20, dtype=np.uint16))
    with pytest.raises(ValueError):
        ShardedBinStream([locked], vocab_size=256)


def test_cosine_lr_schedule_bounds() -> None:
    lr0 = cosine_lr_schedule(
        0, max_steps=100, peak_lr=1e-3, min_lr_ratio=0.1, warmup_steps=10
    )
    assert abs(lr0 - 1e-4) < 1e-12
    lr9 = cosine_lr_schedule(
        9, max_steps=100, peak_lr=1e-3, min_lr_ratio=0.1, warmup_steps=10
    )
    assert abs(lr9 - 1e-3) < 1e-12
    lr_end = cosine_lr_schedule(
        100, max_steps=100, peak_lr=1e-3, min_lr_ratio=0.1, warmup_steps=10
    )
    assert abs(lr_end - 1e-4) < 1e-12


def test_save_resume_exact_config_guard_and_smoke_run(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(7)
    _write_uint16(data / "shard_0.bin", rng.integers(0, 256, size=600, dtype=np.uint16))
    _write_uint16(data / "shard_1.bin", rng.integers(0, 256, size=600, dtype=np.uint16))
    heldout = tmp_path / "heldout.bin"
    _write_uint16(heldout, rng.integers(0, 256, size=400, dtype=np.uint16))

    out1 = tmp_path / "run1"
    s1 = run_gpu_training(
        preset="tiny",
        loop_count=2,
        max_seq=32,
        rope_theta=10000.0,
        train_bins=[data],
        heldout_specs=[("synth", heldout)],
        out_dir=out1,
        steps=2,
        batch_size=2,
        grad_accum=2,
        learning_rate=1e-3,
        min_lr_ratio=0.1,
        warmup_steps=1,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=42,
        dtype_name="fp32",
        grad_checkpoint=True,
        adamw8bit=False,
        use_compile=False,
        log_every=1,
        eval_every=2,
        eval_batches=2,
        ckpt_every=1,
        warmup_bench_steps=1,
        peak_tflops=130.0,
        resume_path=None,
    )
    assert s1["final_step"] == 2
    assert s1["tokens_seen"] == 2 * 2 * 2 * 32
    assert s1["eval_history"] and "synth" in s1["eval_history"][-1]["domains"]
    assert s1["implied_mfu_pct"] is not None
    assert (out1 / "ckpt_final.pt").is_file()
    assert (out1 / "ckpt_final_meta.json").is_file()
    meta = json.loads((out1 / "ckpt_final_meta.json").read_text(encoding="utf-8"))
    assert meta["ckpt_sha256"] == s1["checkpoint"]["ckpt_sha256"]

    # Config mismatch on resume must fail closed.
    wrong_cfg = build_preset_config("tiny", loop_count=1, max_seq=32)
    with pytest.raises(ValueError, match="config_hash mismatch"):
        load_lm_checkpoint(out1 / "ckpt_final.pt", expected_cfg=wrong_cfg)

    # Resume cleanly from step 2 -> step 4.
    out2 = tmp_path / "run2"
    s2 = run_gpu_training(
        preset="tiny",
        loop_count=2,
        max_seq=32,
        rope_theta=10000.0,
        train_bins=[data],
        heldout_specs=[("synth", heldout)],
        out_dir=out2,
        steps=4,
        batch_size=2,
        grad_accum=2,
        learning_rate=1e-3,
        min_lr_ratio=0.1,
        warmup_steps=1,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=42,
        dtype_name="fp32",
        grad_checkpoint=True,
        adamw8bit=False,
        use_compile=False,
        log_every=1,
        eval_every=4,
        eval_batches=2,
        ckpt_every=0,
        warmup_bench_steps=1,
        peak_tflops=None,
        resume_path=out1 / "ckpt_final.pt",
    )
    assert s2["start_step"] == 3
    assert s2["final_step"] == 4
    assert s2["tokens_seen"] == 4 * 2 * 2 * 32

    # Atomic save helper check with dummy state.
    cfg_t = build_preset_config("tiny", loop_count=1)
    m_t = build_modern_lm_model(cfg_t)
    side = save_lm_checkpoint(
        tmp_path / "atomic",
        filename="unit.pt",
        step=1,
        tokens_seen=10,
        model_state=m_t.state_dict(),
        opt_state={},
        scaler_state=None,
        cfg=cfg_t,
    )
    assert Path(side["path"]).is_file()


def test_init_from_weights_only_fresh_lr_and_guards(tmp_path: Path) -> None:
    data_a = tmp_path / "corpus_a.bin"
    data_b = tmp_path / "corpus_b.bin"
    rng = np.random.default_rng(19)
    _write_uint16(data_a, rng.integers(0, 256, size=500, dtype=np.uint16))
    _write_uint16(data_b, rng.integers(0, 256, size=500, dtype=np.uint16))

    base_dir = tmp_path / "base"
    s_base = run_gpu_training(
        preset="tiny",
        loop_count=1,
        max_seq=32,
        rope_theta=10000.0,
        train_bins=[data_a],
        heldout_specs=[],
        out_dir=base_dir,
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
    base_ckpt = base_dir / "ckpt_final.pt"

    # Mutually exclusive with --resume.
    with pytest.raises(ValueError, match="at most one"):
        run_gpu_training(
            preset="tiny",
            loop_count=1,
            max_seq=32,
            rope_theta=10000.0,
            train_bins=[data_b],
            heldout_specs=[],
            out_dir=tmp_path / "bad_both",
            steps=2,
            batch_size=2,
            grad_accum=1,
            learning_rate=5e-4,
            min_lr_ratio=0.1,
            warmup_steps=2,
            weight_decay=0.1,
            grad_clip=1.0,
            seed=10,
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
            resume_path=base_ckpt,
            init_from_path=base_ckpt,
        )

    # Config mismatch must fail closed.
    with pytest.raises(ValueError, match="config_hash mismatch"):
        run_gpu_training(
            preset="tiny",
            loop_count=2,
            max_seq=32,
            rope_theta=10000.0,
            train_bins=[data_b],
            heldout_specs=[],
            out_dir=tmp_path / "bad_cfg",
            steps=2,
            batch_size=2,
            grad_accum=1,
            learning_rate=5e-4,
            min_lr_ratio=0.1,
            warmup_steps=2,
            weight_decay=0.1,
            grad_clip=1.0,
            seed=10,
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
            init_from_path=base_ckpt,
        )

    # Valid continued pretraining: starts at step=1, fresh warmup LR, cumulative tokens_seen.
    cont_dir = tmp_path / "cont"
    s_cont = run_gpu_training(
        preset="tiny",
        loop_count=1,
        max_seq=32,
        rope_theta=10000.0,
        train_bins=[data_b],
        heldout_specs=[],
        out_dir=cont_dir,
        steps=4,
        batch_size=2,
        grad_accum=1,
        learning_rate=5e-4,
        min_lr_ratio=0.1,
        warmup_steps=2,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=10,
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
        init_from_path=base_ckpt,
        stop_at_step=2,
    )
    assert s_cont["start_step"] == 1
    assert s_cont["final_step"] == 2
    assert s_cont["stop_at_step"] == 2
    assert s_cont["init_from_step"] == s_base["final_step"]
    assert s_cont["init_from_tokens_seen"] == s_base["tokens_seen"]
    assert s_cont["session_tokens"] == 2 * 2 * 32
    assert s_cont["tokens_seen"] == s_base["tokens_seen"] + s_cont["session_tokens"]
    expected_lr1 = cosine_lr_schedule(
        0, max_steps=4, peak_lr=5e-4, min_lr_ratio=0.1, warmup_steps=2
    )
    assert abs(s_cont["history"][0]["lr"] - round(expected_lr1, 8)) < 1e-9

    # Subsequent --resume must continue cleanly from step 3 -> 4 with cumulative tokens_seen.
    s_cont2 = run_gpu_training(
        preset="tiny",
        loop_count=1,
        max_seq=32,
        rope_theta=10000.0,
        train_bins=[data_b],
        heldout_specs=[],
        out_dir=tmp_path / "cont2",
        steps=4,
        batch_size=2,
        grad_accum=1,
        learning_rate=5e-4,
        min_lr_ratio=0.1,
        warmup_steps=2,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=10,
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
        resume_path=cont_dir / "ckpt_final.pt",
        stop_at_step=4,
    )
    assert s_cont2["start_step"] == 3
    assert s_cont2["final_step"] == 4
    assert s_cont2["tokens_seen"] == s_base["tokens_seen"] + 4 * 2 * 32
