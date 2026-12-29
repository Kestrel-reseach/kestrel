#!/usr/bin/env python3
"""Pure JAX/Optax TPU v5e-8 trainer for modern B1_modern and Orbit fixed-depth models.

Features:
  - Native BF16 compute with FP32 master weights & AdamW optimizer states
  - Automatic data parallelism + optional 1D parameter sharding across all chips
  - Static padded batch shapes (zero XLA recompiles)
  - Cosine LR schedule with linear warmup + global grad clipping
  - Optional per-block gradient checkpointing (jax.checkpoint)
  - Deterministic uint16 .bin shard streaming with exact resume cursor
  - Disjoint per-domain held-out evaluation (--heldout name=/path.bin)
  - Atomic pure-NumPy (.npz) checkpointing + SHA-256 sidecar JSON
  - Fails closed on locked evaluation paths (assert_not_locked_path)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.orbit_jax import (  # noqa: E402
    PRESETS,
    OrbitJaxConfig,
    build_preset_config,
    build_weight_decay_mask,
    cosine_lr_schedule,
    count_expected_params,
    count_tree_params,
    cross_entropy_loss,
    estimate_flops_per_token,
    forward_logits,
    init_params,
    load_checkpoint_npz,
    save_checkpoint_npz,
)
from kestrel.orbit_probes import assert_not_locked_path  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class BinTokenStream:
    """Deterministic uint16 .bin token reader yielding static (batch, seq_len+1) arrays."""

    def __init__(self, path: Path, *, vocab_size: int) -> None:
        assert_not_locked_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing binary token file: {path}")
        size_bytes = path.stat().st_size
        if size_bytes % 2 != 0:
            raise ValueError(f"Odd byte size in uint16 token file: {path}")
        n_tokens = size_bytes // 2
        if n_tokens < 4:
            raise ValueError(f"Token file too small ({n_tokens} tokens): {path}")
        self.path = path
        self.n_tokens = n_tokens
        self.mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tokens,))
        head_max = int(np.max(self.mm[: min(4096, n_tokens)]))
        if head_max >= vocab_size:
            raise ValueError(
                f"Token ID {head_max} in {path} exceeds vocab_size={vocab_size}"
            )

    def next_batch(
        self, *, step_idx: int, batch_size: int, seq_len: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous (x, y) int32 arrays deterministically indexed by ``step_idx``."""
        span = seq_len + 1
        stride = batch_size * seq_len
        usable = self.n_tokens - span
        if usable <= 0:
            raise ValueError(
                f"Token file {self.path} ({self.n_tokens} tok) shorter than seq_len+1={span}"
            )
        xs = np.empty((batch_size, seq_len), dtype=np.int32)
        ys = np.empty((batch_size, seq_len), dtype=np.int32)
        base = (step_idx * stride) % usable
        for bi in range(batch_size):
            pos = (base + bi * seq_len) % usable
            chunk = np.asarray(self.mm[pos : pos + span], dtype=np.int32)
            xs[bi] = chunk[:-1]
            ys[bi] = chunk[1:]
        return xs, ys


def _parse_heldout_spec(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Expected NAME=PATH for --heldout, got {raw!r}")
    name, p_str = raw.split("=", 1)
    name = name.strip()
    path = Path(p_str.strip())
    if not name:
        raise ValueError(f"Empty heldout name in {raw!r}")
    assert_not_locked_path(path)
    return name, path


def _make_sharding(leaf: Any, mesh: Mesh, *, fsdp: bool) -> NamedSharding:
    if fsdp and hasattr(leaf, "ndim") and leaf.ndim >= 2:
        n_dev = len(mesh.devices)
        if leaf.shape[0] % n_dev == 0:
            return NamedSharding(mesh, P("data", *((None,) * (leaf.ndim - 1))))
        if leaf.shape[1] % n_dev == 0:
            return NamedSharding(mesh, P(None, "data", *((None,) * (leaf.ndim - 2))))
    return NamedSharding(mesh, P())


def run_tpu_training(
    *,
    preset: str = "350m",
    loop_count: int = 1,
    max_seq: int | None = None,
    rope_theta: float = 10000.0,
    train_bin: Path,
    heldout_specs: list[tuple[str, Path]],
    out_dir: Path,
    steps: int = 1000,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 100,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    seed: int = 20260102,
    dtype_name: str = "bfloat16",
    grad_checkpoint: bool = False,
    fsdp: bool = False,
    log_every: int = 50,
    eval_every: int = 250,
    eval_batches: int = 8,
    ckpt_every: int = 500,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    assert_not_locked_path(train_bin)
    assert_not_locked_path(out_dir)
    if resume_dir is not None:
        assert_not_locked_path(resume_dir)
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be >= 1")
    if dtype_name not in {"bfloat16", "float32"}:
        raise ValueError(f"dtype must be bfloat16 or float32, got {dtype_name!r}")

    devices = jax.devices()
    n_devices = len(devices)
    if batch_size % n_devices != 0:
        raise ValueError(
            f"global batch_size={batch_size} must be divisible by n_devices={n_devices}"
        )

    cfg: OrbitJaxConfig = build_preset_config(
        preset, loop_count=loop_count, max_seq=max_seq, rope_theta=rope_theta
    )
    expected_params = count_expected_params(cfg)
    compute_dtype = jnp.bfloat16 if dtype_name == "bfloat16" else jnp.float32

    train_stream = BinTokenStream(train_bin, vocab_size=cfg.vocab)
    heldout_streams = {
        name: BinTokenStream(path, vocab_size=cfg.vocab) for name, path in heldout_specs
    }

    mesh = Mesh(np.array(devices), ("data",))
    data_sharding = NamedSharding(mesh, P("data", None))

    rng = jax.random.PRNGKey(seed)
    params = init_params(rng, cfg)
    actual_params = count_tree_params(params)
    if actual_params != expected_params:
        raise RuntimeError(
            f"Param accounting mismatch: actual={actual_params} vs expected={expected_params}"
        )

    lr_fn = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=min(warmup_steps, max(1, steps)),
        decay_steps=steps,
        end_value=learning_rate * min_lr_ratio,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(grad_clip) if grad_clip > 0.0 else optax.identity(),
        optax.adamw(
            learning_rate=lr_fn,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=weight_decay,
            mask=build_weight_decay_mask(params),
        ),
    )
    opt_state = optimizer.init(params)

    start_step = 0
    tokens_seen = 0
    if resume_dir is not None:
        start_step, tokens_seen, params, opt_state, _ = load_checkpoint_npz(
            resume_dir,
            template_params=params,
            template_opt_state=opt_state,
            expected_cfg=cfg,
        )
        print(
            f"Resumed from {resume_dir}: step={start_step}, tokens_seen={tokens_seen}",
            flush=True,
        )

    if n_devices > 1:
        p_shard = jax.tree_util.tree_map(
            lambda x: _make_sharding(x, mesh, fsdp=fsdp), params
        )
        o_shard = jax.tree_util.tree_map(
            lambda x: _make_sharding(x, mesh, fsdp=fsdp), opt_state
        )
        params = jax.device_put(params, p_shard)
        opt_state = jax.device_put(opt_state, o_shard)
    else:
        p_shard = None
        o_shard = None

    def loss_fn(p: Any, x: jax.Array, y: jax.Array) -> jax.Array:
        logits = forward_logits(
            p,
            x,
            cfg,
            compute_dtype=compute_dtype,
            use_remat=grad_checkpoint,
        )
        return cross_entropy_loss(logits, y)

    @jax.jit
    def train_step(
        p: Any, o: Any, x: jax.Array, y: jax.Array
    ) -> tuple[Any, Any, jax.Array]:
        loss, grads = jax.value_and_grad(loss_fn)(p, x, y)
        updates, new_o = optimizer.update(grads, o, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o, loss

    @jax.jit
    def eval_step(p: Any, x: jax.Array, y: jax.Array) -> jax.Array:
        return loss_fn(p, x, y)

    def _run_heldout_eval(p: Any) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for name, stream in sorted(heldout_streams.items()):
            losses: list[float] = []
            for bi in range(eval_batches):
                ex, ey = stream.next_batch(
                    step_idx=bi, batch_size=batch_size, seq_len=cfg.max_seq
                )
                ex_j = (
                    jax.device_put(ex, data_sharding)
                    if n_devices > 1
                    else jnp.asarray(ex)
                )
                ey_j = (
                    jax.device_put(ey, data_sharding)
                    if n_devices > 1
                    else jnp.asarray(ey)
                )
                losses.append(float(eval_step(p, ex_j, ey_j)))
            mean_loss = float(np.mean(losses))
            results[name] = {
                "tokens": eval_batches * batch_size * cfg.max_seq,
                "loss": round(mean_loss, 4),
            }
        return results

    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    tokens_per_step = batch_size * cfg.max_seq
    flops_per_tok = estimate_flops_per_token(cfg)
    t0 = time.perf_counter()
    session_tokens = 0
    last_loss = float("nan")
    final_step = start_step

    for step in range(start_step + 1, steps + 1):
        bx, by = train_stream.next_batch(
            step_idx=step - 1, batch_size=batch_size, seq_len=cfg.max_seq
        )
        bx_j = jax.device_put(bx, data_sharding) if n_devices > 1 else jnp.asarray(bx)
        by_j = jax.device_put(by, data_sharding) if n_devices > 1 else jnp.asarray(by)

        params, opt_state, loss_val = train_step(params, opt_state, bx_j, by_j)
        last_loss = float(loss_val)
        if not np.isfinite(last_loss):
            raise RuntimeError(f"Training diverged at step {step}: loss={last_loss}")
        tokens_seen += tokens_per_step
        session_tokens += tokens_per_step
        final_step = step

        if (
            step == start_step + 1
            or (log_every > 0 and step % log_every == 0)
            or step == steps
        ):
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_s = session_tokens / elapsed
            cur_lr = cosine_lr_schedule(
                step,
                total_steps=steps,
                max_lr=learning_rate,
                warmup_steps=warmup_steps,
                min_lr_ratio=min_lr_ratio,
            )
            row = {
                "step": step,
                "tokens_seen": tokens_seen,
                "loss": round(last_loss, 4),
                "lr": round(cur_lr, 8),
                "tok_per_sec": round(tok_s, 1),
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(row)
            print(row, flush=True)

        if (
            heldout_streams
            and eval_every > 0
            and (step % eval_every == 0 or step == steps)
        ):
            ev = _run_heldout_eval(params)
            eval_row = {"step": step, "tokens_seen": tokens_seen, "domains": ev}
            eval_history.append(eval_row)
            print(f"[eval step={step}] {ev}", flush=True)

        if ckpt_every > 0 and step % ckpt_every == 0 and step != steps:
            save_checkpoint_npz(
                out_dir,
                step=step,
                tokens_seen=tokens_seen,
                params=params,
                opt_state=opt_state,
                cfg=cfg,
            )

    wall_sec = time.perf_counter() - t0
    ckpt_meta = save_checkpoint_npz(
        out_dir,
        step=final_step,
        tokens_seen=tokens_seen,
        params=params,
        opt_state=opt_state,
        cfg=cfg,
        meta={"preset": preset, "dtype": dtype_name, "fsdp": fsdp},
    )
    summary = {
        "step": "orbit_jax_tpu_train",
        "backend": jax.default_backend(),
        "n_devices": n_devices,
        "device_kind": str(devices[0]),
        "preset": preset,
        "config": asdict(cfg),
        "config_hash": cfg.config_hash,
        "unique_params": actual_params,
        "unique_blocks": cfg.unique_blocks,
        "executed_blocks": cfg.executed_blocks,
        "est_flops_per_token_6nd": flops_per_tok,
        "dtype": dtype_name,
        "grad_checkpoint": grad_checkpoint,
        "fsdp": fsdp,
        "batch_size": batch_size,
        "steps_target": steps,
        "start_step": start_step,
        "final_step": final_step,
        "tokens_seen": tokens_seen,
        "session_tokens": session_tokens,
        "wall_time_sec": round(wall_sec, 2),
        "tokens_per_sec": round(session_tokens / max(1e-6, wall_sec), 1),
        "final_train_loss": round(last_loss, 4),
        "inputs": {
            "train_bin": str(train_bin),
            "train_bin_sha256": _sha256_file(train_bin),
            "train_bin_tokens": train_stream.n_tokens,
            "heldout": {n: str(p) for n, p in heldout_specs},
        },
        "checkpoint": ckpt_meta,
        "history": history,
        "eval_history": eval_history,
    }
    summary_path = out_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {summary_path} (ckpt_sha256={ckpt_meta['ckpt_sha256'][:12]})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="350m", choices=sorted(PRESETS))
    parser.add_argument("--loop-count", type=int, default=1)
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument(
        "--heldout", action="append", default=[], help="NAME=PATH (repeatable)"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    heldout_specs = [_parse_heldout_spec(raw) for raw in args.heldout]
    run_tpu_training(
        preset=args.preset,
        loop_count=args.loop_count,
        max_seq=args.max_seq,
        rope_theta=args.rope_theta,
        train_bin=args.train_bin,
        heldout_specs=heldout_specs,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        dtype_name=args.dtype,
        grad_checkpoint=args.grad_checkpoint,
        fsdp=args.fsdp,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        ckpt_every=args.ckpt_every,
        resume_dir=args.resume,
    )


if __name__ == "__main__":
    main()
