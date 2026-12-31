"""Pure-PyTorch modern LM & Orbit fixed-depth core for GPU pretraining (CUDA/ROCm).

Matches the exact architecture and parameter presets of ``kestrel/orbit_jax.py``
so experiments compare apples-to-apples across Kaggle 2xT4, AIKosh MIG,
AMD MI300X (ROCm), SRM DGX A100, IndiaAI H100, and TPU v5e-8:
  - RMSNorm (pre-norm, eps=1e-6)
  - Cached interleaved RoPE (configurable rope_theta)
  - Grouped-Query Attention (GQA) via ``F.scaled_dot_product_attention`` (causal)
  - SwiGLU MLP (bias=False)
  - Tied input/output token embeddings
  - Sandwich-looped core (``n_pre -> shared n_core x loop_count -> n_coda``)

When ``loop_count == 1`` this is plain ``B1_modern``; when ``loop_count >= 2``
the exact same unique parameters execute extra recurrent passes through the
shared middle core (``orbit_fixed``). Zero online BM25 CPU overhead so GPU MFU
stays high during pretraining.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kestrel.orbit_probes import assert_not_locked_path

# Shared ladder presets (exact match with kestrel/orbit_jax.py).
PRESETS: dict[str, dict[str, int]] = {
    "tiny": {
        "vocab": 256,
        "d_model": 64,
        "d_ff": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_pre": 1,
        "n_core": 1,
        "n_coda": 1,
        "max_seq": 64,
    },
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


@dataclass(frozen=True)
class OrbitLMConfig:
    vocab: int = 32768
    d_model: int = 1024
    d_ff: int = 2816
    n_heads: int = 16
    n_kv_heads: int = 4
    n_pre: int = 10
    n_core: int = 8
    n_coda: int = 10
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
        if self.rms_eps <= 0.0:
            raise ValueError(f"rms_eps must be > 0, got {self.rms_eps}")

    @property
    def unique_blocks(self) -> int:
        return self.n_pre + self.n_core + self.n_coda

    @property
    def executed_blocks(self) -> int:
        return self.n_pre + self.n_core * self.loop_count + self.n_coda

    @property
    def arm_name(self) -> str:
        return (
            "B1_modern" if self.loop_count == 1 else f"Orbit_fixed_L{self.loop_count}"
        )

    @property
    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def build_preset_config(
    preset: str,
    *,
    loop_count: int = 1,
    max_seq: int | None = None,
    rope_theta: float = 10000.0,
) -> OrbitLMConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected {sorted(PRESETS)}")
    spec = dict(PRESETS[preset])
    if max_seq is not None:
        spec["max_seq"] = int(max_seq)
    cfg = OrbitLMConfig(loop_count=int(loop_count), rope_theta=rope_theta, **spec)
    cfg.validate()
    return cfg


def count_expected_params(cfg: OrbitLMConfig) -> int:
    """Exact unique parameter count matching ``kestrel/orbit_jax.py``."""
    cfg.validate()
    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    attn = 2 * cfg.d_model * cfg.d_model + 2 * cfg.d_model * kv_dim
    mlp = 3 * cfg.d_model * cfg.d_ff
    norms = 2 * cfg.d_model
    per_block = attn + mlp + norms
    embed = cfg.vocab * cfg.d_model
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab * cfg.d_model
    final_norm = cfg.d_model
    return embed + cfg.unique_blocks * per_block + final_norm + lm_head


def estimate_flops_per_token(cfg: OrbitLMConfig) -> int:
    """Approximate 6*N_exec training FLOPs per token (forward + backward)."""
    cfg.validate()
    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    per_block = (
        2 * cfg.d_model * cfg.d_model
        + 2 * cfg.d_model * kv_dim
        + 3 * cfg.d_model * cfg.d_ff
        + 2 * cfg.d_model
    )
    n_exec = (
        cfg.vocab * cfg.d_model
        + cfg.executed_blocks * per_block
        + cfg.d_model
        + (0 if cfg.tie_embeddings else cfg.vocab * cfg.d_model)
    )
    return 6 * n_exec


def cosine_lr_schedule(
    step: int,
    *,
    max_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 0,
) -> float:
    """Linear warmup (0 -> peak_lr) followed by cosine decay to peak_lr*min_lr_ratio."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if peak_lr <= 0.0:
        raise ValueError(f"peak_lr must be > 0, got {peak_lr}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = peak_lr * min_lr_ratio
    return min_lr + (peak_lr - min_lr) * cosine


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_bin_paths(inputs: list[Path]) -> list[Path]:
    """Expand files/directories into a sorted, validated list of ``uint16`` ``.bin`` paths."""
    if not inputs:
        raise ValueError("At least one --train-bin file or directory is required")
    resolved: list[Path] = []
    for raw in inputs:
        assert_not_locked_path(raw)
        if raw.is_dir():
            shards = sorted(p for p in raw.glob("*.bin") if p.is_file())
            if not shards:
                raise FileNotFoundError(f"No .bin shards found in directory: {raw}")
            for shard in shards:
                assert_not_locked_path(shard)
                resolved.append(shard)
        elif raw.is_file():
            resolved.append(raw)
        else:
            raise FileNotFoundError(f"Missing binary token path: {raw}")
    # Preserve unique deterministic order.
    deduped: list[Path] = []
    seen: set[Path] = set()
    for p in resolved:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            deduped.append(p)
    return deduped


class ShardedBinStream:
    """Deterministic multi-shard ``uint16`` ``.bin`` reader with contiguous wrap-around.

    Accepts one or more ``.bin`` files (or directories of ``*.bin`` shards) and
    validates locked-path guards, even byte counts, and vocab bounds upfront.
    """

    def __init__(self, paths: list[Path], *, vocab_size: int) -> None:
        self.paths = resolve_bin_paths(paths)
        self.vocab_size = int(vocab_size)
        self.mmaps: list[np.memmap[Any, Any]] = []
        self.lengths: list[int] = []
        self.cum_lengths: list[int] = [0]
        for path in self.paths:
            size_bytes = path.stat().st_size
            if size_bytes % 2 != 0:
                raise ValueError(f"Odd byte size in uint16 token file: {path}")
            n_tokens = size_bytes // 2
            if n_tokens < 4:
                raise ValueError(f"Token file too small ({n_tokens} tokens): {path}")
            mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tokens,))
            head_max = int(np.max(mm[: min(4096, n_tokens)]))
            if head_max >= self.vocab_size:
                raise ValueError(
                    f"Token ID {head_max} in {path} exceeds vocab_size={self.vocab_size}"
                )
            self.mmaps.append(mm)
            self.lengths.append(n_tokens)
            self.cum_lengths.append(self.cum_lengths[-1] + n_tokens)
        self.total_tokens = self.cum_lengths[-1]

    def _read_span(self, start: int, length: int) -> np.ndarray:
        """Read ``length`` contiguous tokens across shard boundaries (wraps modulo total)."""
        out = np.empty((length,), dtype=np.int64)
        written = 0
        pos = start % self.total_tokens
        while written < length:
            # Binary-free linear scan (typically <100 shards; clear and bug-free).
            shard_idx = 0
            for idx in range(len(self.lengths)):
                if pos < self.cum_lengths[idx + 1]:
                    shard_idx = idx
                    break
            local_pos = pos - self.cum_lengths[shard_idx]
            avail = self.lengths[shard_idx] - local_pos
            take = min(avail, length - written)
            out[written : written + take] = self.mmaps[shard_idx][
                local_pos : local_pos + take
            ]
            written += take
            pos = (pos + take) % self.total_tokens
        return out

    def get_batch(
        self,
        *,
        cursor_idx: int,
        batch_size: int,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic ``(x, y)`` int64 arrays indexed by ``cursor_idx``."""
        span = seq_len + 1
        if self.total_tokens <= span:
            raise ValueError(
                f"Total tokens ({self.total_tokens}) must exceed seq_len+1 ({span})"
            )
        stride = batch_size * seq_len
        base = (cursor_idx * stride) % self.total_tokens
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for bi in range(batch_size):
            chunk = self._read_span(base + bi * seq_len, span)
            xs[bi] = chunk[:-1]
            ys[bi] = chunk[1:]
        return xs, ys


def build_modern_lm_model(cfg: OrbitLMConfig, *, grad_checkpoint: bool = False) -> Any:
    """Build the pure-PyTorch modern B1 / Orbit fixed-depth Transformer."""
    cfg.validate()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = cfg.n_kv_heads * head_dim
    n_kv_rep = cfg.n_heads // cfg.n_kv_heads

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = cfg.rms_eps) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if hasattr(F, "rms_norm"):
                return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (out * self.weight.float()).to(x.dtype)

    def _apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # Match q/k dtype (inside autocast, Embedding output is fp32 while Linear output is fp16/bf16).
        c = cos[None, None, : x.shape[2], :].to(x.dtype)
        s = sin[None, None, : x.shape[2], :].to(x.dtype)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

    import inspect

    try:
        has_native_gqa = (
            "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
        )
    except (TypeError, ValueError):
        has_native_gqa = False

    class ModernBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = RMSNorm(cfg.d_model)
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.ln2 = RMSNorm(cfg.d_model)
            self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            h = self.ln1(x)
            q = self.q_proj(h).view(bsz, seq_len, cfg.n_heads, head_dim).transpose(1, 2)
            k = (
                self.k_proj(h)
                .view(bsz, seq_len, cfg.n_kv_heads, head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(h)
                .view(bsz, seq_len, cfg.n_kv_heads, head_dim)
                .transpose(1, 2)
            )
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if n_kv_rep > 1 and has_native_gqa:
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
            else:
                if n_kv_rep > 1:
                    k = k.repeat_interleave(n_kv_rep, dim=1)
                    v = v.repeat_interleave(n_kv_rep, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = (
                attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, cfg.d_model)
            )
            x = x + self.o_proj(attn_out)
            h2 = self.ln2(x)
            return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    class OrbitModernLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.grad_checkpoint = grad_checkpoint
            self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
            self.pre = nn.ModuleList(ModernBlock() for _ in range(cfg.n_pre))
            self.core = nn.ModuleList(ModernBlock() for _ in range(cfg.n_core))
            self.coda = nn.ModuleList(ModernBlock() for _ in range(cfg.n_coda))
            self.ln_f = RMSNorm(cfg.d_model)
            self.lm_head = (
                None
                if cfg.tie_embeddings
                else nn.Linear(cfg.d_model, cfg.vocab, bias=False)
            )

            inv_freq = 1.0 / (
                cfg.rope_theta
                ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            )
            pos = torch.arange(cfg.max_seq, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            self.register_buffer("rope_cos", freqs.cos(), persistent=False)
            self.register_buffer("rope_sin", freqs.sin(), persistent=False)

            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def _run_block(
            self,
            block: ModernBlock,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
        ) -> torch.Tensor:
            if self.grad_checkpoint and self.training:
                return ckpt_fn(block, x, cos, sin, use_reentrant=False)
            return block(x, cos, sin)

        def forward(
            self,
            idx: torch.Tensor,
            targets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            _, seq_len = idx.shape
            if seq_len > self.cfg.max_seq:
                raise ValueError(
                    f"Input seq_len={seq_len} exceeds model max_seq={self.cfg.max_seq}"
                )
            x = self.embed(idx)
            cos = self.rope_cos[:seq_len]
            sin = self.rope_sin[:seq_len]
            for block in self.pre:
                x = self._run_block(block, x, cos, sin)
            for _ in range(self.cfg.loop_count):
                for block in self.core:
                    x = self._run_block(block, x, cos, sin)
            for block in self.coda:
                x = self._run_block(block, x, cos, sin)
            x = self.ln_f(x)
            if self.lm_head is None:
                logits = F.linear(x, self.embed.weight)
            else:
                logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits.reshape(-1, self.cfg.vocab),
                    targets.reshape(-1),
                )
            return logits, loss

    return OrbitModernLM()


def save_lm_checkpoint(
    out_dir: Path,
    *,
    filename: str = "ckpt_latest.pt",
    step: int,
    tokens_seen: int,
    model_state: dict[str, Any],
    opt_state: dict[str, Any],
    scaler_state: dict[str, Any] | None,
    cfg: OrbitLMConfig,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a resumable PyTorch checkpoint + SHA-256 sidecar JSON."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    tmp = out_dir / f".{filename}.tmp.{os.getpid()}"
    payload: dict[str, Any] = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": asdict(cfg),
        "config_hash": cfg.config_hash,
        "model": model_state,
        "optimizer": opt_state,
        "scaler": scaler_state,
        "meta": meta or {},
    }
    torch.save(payload, tmp)
    os.replace(tmp, target)
    ckpt_sha = sha256_file(target)
    sidecar = {
        "path": str(target),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config_hash": cfg.config_hash,
        "ckpt_sha256": ckpt_sha,
        "bytes": target.stat().st_size,
    }
    meta_path = out_dir / f"{target.stem}_meta.json"
    meta_tmp = out_dir / f".{target.stem}_meta.json.tmp.{os.getpid()}"
    meta_tmp.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return sidecar


def load_lm_checkpoint(
    ckpt_path: Path,
    *,
    expected_cfg: OrbitLMConfig,
) -> dict[str, Any]:
    """Load and validate a resumable checkpoint (fails closed on config mismatch)."""
    import torch

    assert_not_locked_path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config_hash" not in ckpt:
        raise ValueError(f"Malformed checkpoint payload in {ckpt_path}")
    if ckpt["config_hash"] != expected_cfg.config_hash:
        raise ValueError(
            "Checkpoint config_hash mismatch: "
            f"ckpt={ckpt['config_hash'][:12]} vs expected={expected_cfg.config_hash[:12]}"
        )
    return ckpt
