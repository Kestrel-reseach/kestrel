"""Pure JAX/Optax modern Orbit/B1 Transformer for TPU v5e-8 and CPU tests.

Implements the exact modern architecture validated in PyTorch:
  - RMSNorm (pre-norm, epsilon=1e-6)
  - Dynamic RoPE (rotary position embeddings, configurable rope_theta)
  - Grouped-Query Attention (GQA) with causal masking
  - SwiGLU MLP (bias=False)
  - Tied input/output token embeddings
  - Sandwich-looped Orbit core (n_pre -> shared n_core x loop_count -> n_coda)

When ``loop_count == 1`` this is plain ``B1_modern``; when ``loop_count >= 2``
the exact same unique parameters execute extra recurrent passes through the
shared middle core (``orbit_fixed``). Uses pure JAX pytrees (no Flax/Orbax
version lock-in) so it runs cleanly on any Kaggle TPU image and on local CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class OrbitJaxConfig:
    vocab: int = 32768
    d_model: int = 768
    d_ff: int = 2368
    n_heads: int = 12
    n_kv_heads: int = 4
    n_pre: int = 4
    n_core: int = 1
    n_coda: int = 4
    loop_count: int = 1
    max_seq: int = 2048
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    tie_embeddings: bool = True

    def validate(self) -> None:
        if self.vocab < 2 or self.vocab > 65536:
            raise ValueError(f"vocab must be in [2, 65536], got {self.vocab}")
        if self.d_model < 4 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be >=4 and divisible by n_heads={self.n_heads}"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} must be even for RoPE")
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_kv_heads={self.n_kv_heads} must divide n_heads={self.n_heads}"
            )
        if self.d_ff < 4:
            raise ValueError(f"d_ff must be >= 4, got {self.d_ff}")
        if self.n_pre < 0 or self.n_core < 1 or self.n_coda < 0:
            raise ValueError(
                f"Invalid block split: n_pre={self.n_pre}, n_core={self.n_core}, n_coda={self.n_coda}"
            )
        if self.loop_count < 1:
            raise ValueError(f"loop_count must be >= 1, got {self.loop_count}")
        if self.max_seq < 2:
            raise ValueError(f"max_seq must be >= 2, got {self.max_seq}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")

    @property
    def unique_blocks(self) -> int:
        return self.n_pre + self.n_core + self.n_coda

    @property
    def executed_blocks(self) -> int:
        return self.n_pre + self.n_core * self.loop_count + self.n_coda

    @property
    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


# Standard ladder presets (all hidden dims are multiples of 128 for TPU MXUs).
PRESETS: dict[str, dict[str, int]] = {
    "91m": {
        "vocab": 32768,
        "d_model": 768,
        "d_ff": 2368,
        "n_heads": 12,
        "n_kv_heads": 4,
        "n_pre": 4,
        "n_core": 1,
        "n_coda": 4,
        "max_seq": 512,
    },
    "350m": {
        "vocab": 32768,
        "d_model": 1024,
        "d_ff": 2816,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_pre": 10,
        "n_core": 8,
        "n_coda": 10,
        "max_seq": 2048,
    },
    "1b": {
        "vocab": 32768,
        "d_model": 2048,
        "d_ff": 5632,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_pre": 8,
        "n_core": 6,
        "n_coda": 8,
        "max_seq": 2048,
    },
}


def build_preset_config(
    preset: str,
    *,
    loop_count: int = 1,
    max_seq: int | None = None,
    rope_theta: float = 10000.0,
) -> OrbitJaxConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected {sorted(PRESETS)}")
    spec = dict(PRESETS[preset])
    if max_seq is not None:
        spec["max_seq"] = int(max_seq)
    cfg = OrbitJaxConfig(loop_count=int(loop_count), rope_theta=rope_theta, **spec)
    cfg.validate()
    return cfg


def count_expected_params(cfg: OrbitJaxConfig) -> int:
    cfg.validate()
    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    attn = 2 * cfg.d_model * cfg.d_model + 2 * cfg.d_model * kv_dim
    mlp = 3 * cfg.d_model * cfg.d_ff
    norms = 2 * cfg.d_model
    per_block = attn + mlp + norms
    emb = cfg.vocab * cfg.d_model
    head = 0 if cfg.tie_embeddings else cfg.vocab * cfg.d_model
    return emb + cfg.unique_blocks * per_block + cfg.d_model + head


def estimate_flops_per_token(cfg: OrbitJaxConfig) -> int:
    """Rough forward+backward FLOPs/tok (6N-style, scaling by executed/unique blocks)."""
    cfg.validate()
    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    per_block = (
        2 * cfg.d_model * cfg.d_model
        + 2 * cfg.d_model * kv_dim
        + 3 * cfg.d_model * cfg.d_ff
    )
    active_non_attn = cfg.executed_blocks * per_block + cfg.vocab * cfg.d_model
    # 6 * active_params + 12 * executed_blocks * d_model * seq_len attention term.
    attn_term = 12 * cfg.executed_blocks * cfg.d_model * cfg.max_seq
    return 6 * active_non_attn + attn_term


def _init_block(
    key: jax.Array, cfg: OrbitJaxConfig, resid_scale: float
) -> dict[str, jax.Array]:
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
    d = cfg.d_model
    head_dim = d // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    std = 0.02
    out_std = std / math.sqrt(2.0 * max(1, resid_scale))
    return {
        "rms_attn": jnp.ones((d,), dtype=jnp.float32),
        "wq": jax.random.normal(k1, (d, d), jnp.float32) * std,
        "wk": jax.random.normal(k2, (d, kv_dim), jnp.float32) * std,
        "wv": jax.random.normal(k3, (d, kv_dim), jnp.float32) * std,
        "wo": jax.random.normal(k4, (d, d), jnp.float32) * out_std,
        "rms_mlp": jnp.ones((d,), dtype=jnp.float32),
        "w_gate": jax.random.normal(k5, (d, cfg.d_ff), jnp.float32) * std,
        "w_up": jax.random.normal(k6, (d, cfg.d_ff), jnp.float32) * std,
        "w_down": jax.random.normal(k7, (cfg.d_ff, d), jnp.float32) * out_std,
    }


def init_params(key: jax.Array, cfg: OrbitJaxConfig) -> dict[str, Any]:
    cfg.validate()
    keys = jax.random.split(key, cfg.unique_blocks + 2)
    resid_scale = float(cfg.executed_blocks)
    params: dict[str, Any] = {
        "embed": jax.random.normal(keys[0], (cfg.vocab, cfg.d_model), jnp.float32)
        * 0.02,
        "rms_final": jnp.ones((cfg.d_model,), jnp.float32),
        "pre": [_init_block(keys[1 + i], cfg, resid_scale) for i in range(cfg.n_pre)],
        "core": [
            _init_block(keys[1 + cfg.n_pre + i], cfg, resid_scale)
            for i in range(cfg.n_core)
        ],
        "coda": [
            _init_block(keys[1 + cfg.n_pre + cfg.n_core + i], cfg, resid_scale)
            for i in range(cfg.n_coda)
        ],
    }
    if not cfg.tie_embeddings:
        params["lm_head"] = (
            jax.random.normal(keys[-1], (cfg.d_model, cfg.vocab), jnp.float32) * 0.02
        )
    return params


def count_tree_params(params: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def build_weight_decay_mask(params: Any) -> Any:
    """Apply AdamW weight decay only to >=2D matrices (exclude RMSNorm & embeddings)."""

    def _is_decay(path: tuple[Any, ...], leaf: jax.Array) -> bool:
        if leaf.ndim < 2:
            return False
        if path and getattr(path[0], "key", None) in {"embed", "lm_head"}:
            return False
        return True

    return jax.tree_util.tree_map_with_path(_is_decay, params)


def _rmsnorm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def precompute_rope_tables(
    seq_len: int, head_dim: int, theta: float
) -> tuple[jax.Array, jax.Array]:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = positions[:, None] * freqs[None, :]
    return jnp.cos(angles), jnp.sin(angles)


def _apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    half = x.shape[-1] // 2
    x1 = x[..., :half].astype(jnp.float32)
    x2 = x[..., half:].astype(jnp.float32)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return jnp.concatenate([out1, out2], axis=-1).astype(x.dtype)


def _forward_block(
    block: dict[str, jax.Array],
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: OrbitJaxConfig,
    compute_dtype: Any,
) -> jax.Array:
    bsz, seq_len, d_model = x.shape
    head_dim = d_model // cfg.n_heads
    n_rep = cfg.n_heads // cfg.n_kv_heads

    h = _rmsnorm(x, block["rms_attn"], cfg.rms_eps).astype(compute_dtype)
    q = jnp.matmul(h, block["wq"].astype(compute_dtype)).reshape(
        bsz, seq_len, cfg.n_heads, head_dim
    )
    k = jnp.matmul(h, block["wk"].astype(compute_dtype)).reshape(
        bsz, seq_len, cfg.n_kv_heads, head_dim
    )
    v = jnp.matmul(h, block["wv"].astype(compute_dtype)).reshape(
        bsz, seq_len, cfg.n_kv_heads, head_dim
    )
    q = jnp.transpose(q, (0, 2, 1, 3))
    k = jnp.transpose(k, (0, 2, 1, 3))
    v = jnp.transpose(v, (0, 2, 1, 3))

    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)

    if n_rep > 1:
        k = jnp.repeat(k, n_rep, axis=1)
        v = jnp.repeat(v, n_rep, axis=1)

    scale = 1.0 / math.sqrt(float(head_dim))
    scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)).astype(jnp.float32) * scale
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    scores = jnp.where(causal[None, None, :, :], scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1).astype(compute_dtype)
    attn = jnp.matmul(probs, v)
    attn = jnp.transpose(attn, (0, 2, 1, 3)).reshape(bsz, seq_len, d_model)
    x = x + jnp.matmul(attn, block["wo"].astype(compute_dtype)).astype(x.dtype)

    h2 = _rmsnorm(x, block["rms_mlp"], cfg.rms_eps).astype(compute_dtype)
    gate = jax.nn.silu(jnp.matmul(h2, block["w_gate"].astype(compute_dtype)))
    up = jnp.matmul(h2, block["w_up"].astype(compute_dtype))
    ff = jnp.matmul(gate * up, block["w_down"].astype(compute_dtype)).astype(x.dtype)
    return x + ff


def forward_logits(
    params: dict[str, Any],
    tokens: jax.Array,
    cfg: OrbitJaxConfig,
    *,
    compute_dtype: Any = jnp.bfloat16,
    use_remat: bool = False,
) -> jax.Array:
    """Compute next-token logits ``(B, T, vocab)`` in float32."""
    _, seq_len = tokens.shape
    head_dim = cfg.d_model // cfg.n_heads
    cos, sin = precompute_rope_tables(seq_len, head_dim, cfg.rope_theta)

    x = params["embed"][tokens].astype(compute_dtype)
    blk_fn = _forward_block
    if use_remat:
        blk_fn = jax.checkpoint(
            lambda b, h: _forward_block(b, h, cos, sin, cfg, compute_dtype)
        )
        for blk in params["pre"]:
            x = blk_fn(blk, x)
        for _ in range(cfg.loop_count):
            for blk in params["core"]:
                x = blk_fn(blk, x)
        for blk in params["coda"]:
            x = blk_fn(blk, x)
    else:
        for blk in params["pre"]:
            x = blk_fn(blk, x, cos, sin, cfg, compute_dtype)
        for _ in range(cfg.loop_count):
            for blk in params["core"]:
                x = blk_fn(blk, x, cos, sin, cfg, compute_dtype)
        for blk in params["coda"]:
            x = blk_fn(blk, x, cos, sin, cfg, compute_dtype)

    x = _rmsnorm(x, params["rms_final"], cfg.rms_eps).astype(compute_dtype)
    if cfg.tie_embeddings:
        logits = jnp.matmul(x, params["embed"].astype(compute_dtype).T)
    else:
        logits = jnp.matmul(x, params["lm_head"].astype(compute_dtype))
    return logits.astype(jnp.float32)


def cross_entropy_loss(
    logits: jax.Array,
    targets: jax.Array,
    *,
    ignore_index: int = -100,
) -> jax.Array:
    """Exact mean cross-entropy over non-ignored positions."""
    mask = (targets != ignore_index).astype(jnp.float32)
    safe_targets = jnp.where(targets != ignore_index, targets, 0)
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    nll = -jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1).squeeze(-1)
    return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def cosine_lr_schedule(
    step: int,
    *,
    total_steps: int,
    max_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio * max_lr``."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * float(step) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def save_checkpoint_npz(
    out_dir: Path,
    *,
    step: int,
    tokens_seen: int,
    params: Any,
    opt_state: Any,
    cfg: OrbitJaxConfig,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a JAX pytree checkpoint via pure NumPy (.npz) + JSON metadata.

    Avoids unsafe pickle deserialization and stays portable across JAX versions.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    p_leaves, p_def = jax.tree_util.tree_flatten(params)
    o_leaves, o_def = jax.tree_util.tree_flatten(opt_state)

    arrays: dict[str, np.ndarray] = {}
    for i, leaf in enumerate(p_leaves):
        arrays[f"p_{i}"] = np.asarray(jax.device_get(leaf))
    for i, leaf in enumerate(o_leaves):
        arrays[f"o_{i}"] = np.asarray(jax.device_get(leaf))

    ckpt_path = out_dir / "ckpt_latest.npz"
    tmp_path = out_dir / "ckpt_latest.tmp.npz"
    with tmp_path.open("wb") as handle:
        np.savez(handle, **arrays)
    tmp_path.replace(ckpt_path)

    digest = hashlib.sha256()
    with ckpt_path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)

    payload = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "n_param_leaves": len(p_leaves),
        "n_opt_leaves": len(o_leaves),
        "config": asdict(cfg),
        "config_hash": cfg.config_hash,
        "ckpt_file": ckpt_path.name,
        "ckpt_sha256": digest.hexdigest(),
        "ckpt_bytes": ckpt_path.stat().st_size,
        "meta": meta or {},
    }
    meta_path = out_dir / "ckpt_meta.json"
    meta_tmp = out_dir / "ckpt_meta.tmp.json"
    meta_tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)
    return payload


def load_checkpoint_npz(
    ckpt_dir: Path,
    *,
    template_params: Any,
    template_opt_state: Any,
    expected_cfg: OrbitJaxConfig,
) -> tuple[int, int, Any, Any, dict[str, Any]]:
    """Restore a pure NumPy (.npz) checkpoint strictly matching ``expected_cfg``."""
    meta_path = ckpt_dir / "ckpt_meta.json"
    ckpt_path = ckpt_dir / "ckpt_latest.npz"
    if not meta_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing ckpt_meta.json or ckpt_latest.npz in {ckpt_dir}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("config_hash") != expected_cfg.config_hash:
        raise ValueError(
            f"Checkpoint config_hash mismatch: saved={meta.get('config_hash')} "
            f"vs expected={expected_cfg.config_hash}"
        )

    p_tmpl, p_def = jax.tree_util.tree_flatten(template_params)
    o_tmpl, o_def = jax.tree_util.tree_flatten(template_opt_state)
    if len(p_tmpl) != int(meta["n_param_leaves"]) or len(o_tmpl) != int(
        meta["n_opt_leaves"]
    ):
        raise ValueError("Checkpoint leaf count mismatch against model/optimizer")

    with np.load(ckpt_path, allow_pickle=False) as data:
        p_loaded = [
            jnp.asarray(data[f"p_{i}"], dtype=t.dtype) for i, t in enumerate(p_tmpl)
        ]
        o_loaded = [
            jnp.asarray(data[f"o_{i}"], dtype=t.dtype) for i, t in enumerate(o_tmpl)
        ]

    params = jax.tree_util.tree_unflatten(p_def, p_loaded)
    opt_state = jax.tree_util.tree_unflatten(o_def, o_loaded)
    return int(meta["step"]), int(meta["tokens_seen"]), params, opt_state, meta
