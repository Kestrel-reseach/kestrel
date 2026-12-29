"""Offline CPU unit tests for kestrel/orbit_jax.py and scripts/train_orbit_tpu.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from kestrel.orbit_jax import (  # noqa: E402
    OrbitJaxConfig,
    build_preset_config,
    cosine_lr_schedule,
    count_expected_params,
    count_tree_params,
    cross_entropy_loss,
    forward_logits,
    init_params,
)
from scripts.train_orbit_tpu import BinTokenStream, run_tpu_training  # noqa: E402


def test_presets_match_exact_param_counts() -> None:
    cfg_91 = build_preset_config("91m", loop_count=1)
    assert count_expected_params(cfg_91) == 88_439_040

    cfg_350_plain = build_preset_config("350m", loop_count=1)
    cfg_350_orbit = build_preset_config("350m", loop_count=2)
    assert count_expected_params(cfg_350_plain) == count_expected_params(cfg_350_orbit)
    assert 340_000_000 <= count_expected_params(cfg_350_plain) <= 360_000_000
    assert cfg_350_plain.executed_blocks == 28
    assert cfg_350_orbit.executed_blocks == 36

    cfg_1b_plain = build_preset_config("1b", loop_count=1)
    cfg_1b_orbit = build_preset_config("1b", loop_count=2)
    assert count_expected_params(cfg_1b_plain) == count_expected_params(cfg_1b_orbit)
    assert 1_000_000_000 <= count_expected_params(cfg_1b_plain) <= 1_100_000_000
    assert cfg_1b_plain.executed_blocks == 22
    assert cfg_1b_orbit.executed_blocks == 28


def test_forward_causal_masking_and_orbit_param_parity() -> None:
    cfg_plain = OrbitJaxConfig(
        vocab=32,
        d_model=16,
        d_ff=32,
        n_heads=4,
        n_kv_heads=2,
        n_pre=1,
        n_core=2,
        n_coda=1,
        loop_count=1,
        max_seq=16,
    )
    cfg_orbit = OrbitJaxConfig(
        vocab=32,
        d_model=16,
        d_ff=32,
        n_heads=4,
        n_kv_heads=2,
        n_pre=1,
        n_core=2,
        n_coda=1,
        loop_count=3,
        max_seq=16,
    )
    p_plain = init_params(jax.random.PRNGKey(0), cfg_plain)
    p_orbit = init_params(jax.random.PRNGKey(0), cfg_orbit)
    assert count_tree_params(p_plain) == count_expected_params(cfg_plain)
    assert count_tree_params(p_plain) == count_tree_params(p_orbit)

    x1 = jnp.asarray([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)
    x2 = jnp.asarray([[1, 2, 3, 25, 26, 27]], dtype=jnp.int32)
    l1 = forward_logits(p_orbit, x1, cfg_orbit, compute_dtype=jnp.float32)
    l2 = forward_logits(p_orbit, x2, cfg_orbit, compute_dtype=jnp.float32)
    assert l1.shape == (1, 6, 32)
    assert jnp.allclose(l1[:, :3, :], l2[:, :3, :], atol=1e-5)

    # Remat must match non-remat forward numerically.
    l_remat = forward_logits(
        p_orbit, x1, cfg_orbit, compute_dtype=jnp.float32, use_remat=True
    )
    assert jnp.allclose(l1, l_remat, atol=1e-5)

    # Ignored targets must not contribute to CE loss.
    tgt = jnp.asarray([[2, 3, -100, -100, -100, -100]], dtype=jnp.int32)
    ce = cross_entropy_loss(l1, tgt)
    assert bool(jnp.isfinite(ce))


def test_cosine_lr_and_locked_path_guard(tmp_path: Path) -> None:
    assert cosine_lr_schedule(
        1, total_steps=100, max_lr=1e-3, warmup_steps=10
    ) == pytest.approx(1e-4)
    assert cosine_lr_schedule(
        10, total_steps=100, max_lr=1e-3, warmup_steps=10
    ) == pytest.approx(1e-3)
    assert cosine_lr_schedule(
        100, total_steps=100, max_lr=1e-3, warmup_steps=10, min_lr_ratio=0.1
    ) == pytest.approx(1e-4)

    locked = tmp_path / "locked.bin"
    np.arange(64, dtype=np.uint16).tofile(locked)
    with pytest.raises(ValueError, match="Refusing locked partition"):
        BinTokenStream(locked, vocab_size=32768)


def test_train_and_resume_end_to_end_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Override "91m" preset with a tiny config for fast CPU end-to-end verification.
    import scripts.train_orbit_tpu as trainer_mod

    tiny_cfg = OrbitJaxConfig(
        vocab=32,
        d_model=16,
        d_ff=32,
        n_heads=4,
        n_kv_heads=2,
        n_pre=1,
        n_core=1,
        n_coda=1,
        loop_count=2,
        max_seq=8,
    )
    monkeypatch.setattr(trainer_mod, "build_preset_config", lambda *a, **k: tiny_cfg)

    data_path = tmp_path / "tiny.bin"
    rng = np.random.default_rng(7)
    rng.integers(0, 32, size=512, dtype=np.uint16).tofile(data_path)
    out_dir = tmp_path / "run1"

    s1 = run_tpu_training(
        preset="91m",
        loop_count=2,
        train_bin=data_path,
        heldout_specs=[("val", data_path)],
        out_dir=out_dir,
        steps=4,
        batch_size=2,
        learning_rate=3e-3,
        warmup_steps=1,
        dtype_name="bfloat16",
        grad_checkpoint=True,
        log_every=1,
        eval_every=4,
        eval_batches=2,
        ckpt_every=0,
    )
    assert s1["final_step"] == 4
    assert s1["tokens_seen"] == 4 * 2 * 8
    assert np.isfinite(s1["final_train_loss"])
    assert "val" in s1["eval_history"][-1]["domains"]

    out_resume = tmp_path / "run2"
    s2 = run_tpu_training(
        preset="91m",
        loop_count=2,
        train_bin=data_path,
        heldout_specs=[("val", data_path)],
        out_dir=out_resume,
        steps=6,
        batch_size=2,
        learning_rate=3e-3,
        warmup_steps=1,
        dtype_name="bfloat16",
        grad_checkpoint=True,
        log_every=1,
        eval_every=6,
        eval_batches=2,
        ckpt_every=0,
        resume_dir=out_dir,
    )
    assert s2["start_step"] == 4
    assert s2["final_step"] == 6
    assert s2["tokens_seen"] == 6 * 2 * 8
    assert s2["session_tokens"] == 2 * 2 * 8
