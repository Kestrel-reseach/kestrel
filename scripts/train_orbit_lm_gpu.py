#!/usr/bin/env python3
"""Portable pure-LM PyTorch trainer for B1_modern and Orbit fixed-depth models.

Runs unchanged across Kaggle 2xT4 (CUDA DDP), AIKosh MIG, Lightning L4,
AMD MI300X (ROCm), SRM DGX A100, and IndiaAI H100 — zero online BM25 CPU
overhead so GPU MFU stays high during pretraining.

Examples:
  Single GPU:
    python scripts/train_orbit_lm_gpu.py --preset 350m --loop-count 1 \
      --train-bin data/train.bin --heldout fineweb=data/heldout_fineweb_edu.bin \
      --out-dir out/b1_350m --batch-size 4 --grad-accum 8 --dtype fp16 \
      --grad-checkpoint --steps 200

  Multi-GPU DDP (Kaggle 2xT4):
    torchrun --standalone --nproc_per_node=2 scripts/train_orbit_lm_gpu.py \
      --preset 350m --loop-count 1 --train-bin data/ \
      --heldout fineweb=data/heldout_fineweb_edu.bin \
      --out-dir out/b1_350m --batch-size 4 --grad-accum 8 --dtype fp16 \
      --grad-checkpoint --steps 5000 --peak-tflops 130
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.orbit_lm_gpu import (  # noqa: E402
    PRESETS,
    OrbitLMConfig,
    ShardedBinStream,
    build_modern_lm_model,
    build_preset_config,
    cosine_lr_schedule,
    count_expected_params,
    estimate_flops_per_token,
    load_lm_checkpoint,
    save_lm_checkpoint,
    sha256_file,
)
from kestrel.orbit_probes import assert_not_locked_path  # noqa: E402

LOGGER = logging.getLogger("train_orbit_lm_gpu")


def _git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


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


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _setup_ddp() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        import torch
        import torch.distributed as dist

        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def _cleanup_ddp(is_ddp: bool) -> None:
    if is_ddp:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


def _autocast_ctx(dtype_name: str, device: Any) -> Any:
    import torch

    if device.type != "cuda" or dtype_name == "fp32":
        return contextlib.nullcontext()
    dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    return torch.amp.autocast("cuda", dtype=dtype)


def _build_optimizer(
    model: Any,
    *,
    learning_rate: float,
    weight_decay: float,
    use_adamw8bit: bool,
    device_type: str,
) -> Any:
    import torch

    decay_params = []
    nodecay_params = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    if use_adamw8bit:
        import bitsandbytes as bnb  # type: ignore[import-not-found]

        return bnb.optim.AdamW8bit(
            param_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8
        )
    fused = (
        device_type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    )
    kwargs: dict[str, Any] = {
        "lr": learning_rate,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
    }
    if fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs)


def run_gpu_training(
    *,
    preset: str,
    loop_count: int,
    max_seq: int | None,
    rope_theta: float,
    train_bins: list[Path],
    heldout_specs: list[tuple[str, Path]],
    out_dir: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    learning_rate: float,
    min_lr_ratio: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    dtype_name: str,
    grad_checkpoint: bool,
    adamw8bit: bool,
    use_compile: bool,
    log_every: int,
    eval_every: int,
    eval_batches: int,
    ckpt_every: int,
    warmup_bench_steps: int,
    peak_tflops: float | None,
    resume_path: Path | None,
    init_from_path: Path | None = None,
    stop_at_step: int | None = None,
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    if steps < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("steps, batch_size, and grad_accum must be >= 1")
    if resume_path is not None and init_from_path is not None:
        raise ValueError("Specify at most one of --resume or --init-from")
    if stop_at_step is not None and (stop_at_step < 1 or stop_at_step > steps):
        raise ValueError(f"stop_at_step={stop_at_step} must be in [1, steps={steps}]")
    if dtype_name not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    is_ddp, rank, local_rank, world_size = _setup_ddp()
    is_main = rank == 0
    try:
        device = (
            torch.device("cuda", local_rank)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        )
        _seed_everything(seed + rank)

        cfg: OrbitLMConfig = build_preset_config(
            preset, loop_count=loop_count, max_seq=max_seq, rope_theta=rope_theta
        )
        expected_params = count_expected_params(cfg)
        flops_per_tok = estimate_flops_per_token(cfg)

        train_stream = ShardedBinStream(train_bins, vocab_size=cfg.vocab)
        heldout_streams: list[tuple[str, ShardedBinStream]] = [
            (name, ShardedBinStream([path], vocab_size=cfg.vocab))
            for name, path in heldout_specs
        ]

        raw_model = build_modern_lm_model(cfg, grad_checkpoint=grad_checkpoint).to(
            device
        )
        actual_params = sum(p.numel() for p in raw_model.parameters())
        if actual_params != expected_params:
            raise RuntimeError(
                f"Param count mismatch: actual={actual_params} vs expected={expected_params}"
            )

        optimizer = _build_optimizer(
            raw_model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            use_adamw8bit=adamw8bit,
            device_type=device.type,
        )
        use_scaler = device.type == "cuda" and dtype_name == "fp16"
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        start_step = 1
        tokens_seen = 0
        init_from_step: int | None = None
        init_from_tokens_seen: int | None = None
        if resume_path is not None:
            ckpt = load_lm_checkpoint(resume_path, expected_cfg=cfg)
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if use_scaler and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            start_step = int(ckpt["step"]) + 1
            tokens_seen = int(ckpt["tokens_seen"])
            if is_main:
                LOGGER.info(
                    "Resumed from %s (start_step=%d, tokens_seen=%d)",
                    resume_path,
                    start_step,
                    tokens_seen,
                )
        elif init_from_path is not None:
            # Continued pretraining: load model weights only, reset optimizer/LR/cursor.
            ckpt = load_lm_checkpoint(init_from_path, expected_cfg=cfg)
            raw_model.load_state_dict(ckpt["model"])
            init_from_step = int(ckpt.get("step", 0))
            init_from_tokens_seen = int(ckpt.get("tokens_seen", 0))
            tokens_seen = init_from_tokens_seen
            if is_main:
                LOGGER.info(
                    "Initialized weights from %s (prev_step=%d, prev_tokens_seen=%d; "
                    "fresh optimizer/LR/cursor at step=1)",
                    init_from_path,
                    init_from_step,
                    init_from_tokens_seen,
                )

        model: Any = raw_model
        if use_compile and hasattr(torch, "compile"):
            model = torch.compile(model)
        if is_ddp:
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
            )

        tokens_per_step = batch_size * grad_accum * world_size * cfg.max_seq
        history: list[dict[str, Any]] = []
        eval_history: list[dict[str, Any]] = []
        last_loss = float("nan")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def _run_heldout_eval() -> dict[str, float]:
            raw_model.eval()
            results: dict[str, float] = {}
            with torch.inference_mode():
                for name, stream in heldout_streams:
                    total_nll = 0.0
                    total_tok = 0
                    for ei in range(eval_batches):
                        xs, ys = stream.get_batch(
                            cursor_idx=ei,
                            batch_size=batch_size,
                            seq_len=cfg.max_seq,
                        )
                        x = torch.from_numpy(xs).to(device, non_blocking=True)
                        y = torch.from_numpy(ys).to(device, non_blocking=True)
                        with _autocast_ctx(dtype_name, device):
                            _, loss = raw_model(x, targets=y)
                        n_tok = int(y.numel())
                        total_nll += float(loss.item()) * n_tok
                        total_tok += n_tok
                    results[name] = round(total_nll / max(1, total_tok), 4)
            raw_model.train()
            return results

        if is_main:
            LOGGER.info(
                "Start %s (%s): params=%d unique_blk=%d exec_blk=%d seq=%d "
                "bs=%dx%dx%d=%d tok/step dtype=%s device=%s shards=%d train_tok=%d",
                preset,
                cfg.arm_name,
                actual_params,
                cfg.unique_blocks,
                cfg.executed_blocks,
                cfg.max_seq,
                batch_size,
                grad_accum,
                world_size,
                tokens_per_step,
                dtype_name,
                device_name,
                len(train_stream.paths),
                train_stream.total_tokens,
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        model.train()
        t_start = time.perf_counter()
        t_bench_start: float | None = None
        bench_tokens = 0
        end_step = steps if stop_at_step is None else stop_at_step
        if end_step < start_step:
            raise ValueError(
                f"stop_at_step={end_step} is earlier than resumed start_step={start_step}"
            )
        final_step = start_step - 1

        for step in range(start_step, end_step + 1):
            cur_lr = cosine_lr_schedule(
                step - 1,
                max_steps=steps,
                peak_lr=learning_rate,
                min_lr_ratio=min_lr_ratio,
                warmup_steps=warmup_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(grad_accum):
                cursor = ((step - 1) * grad_accum + micro) * world_size + rank
                xs, ys = train_stream.get_batch(
                    cursor_idx=cursor,
                    batch_size=batch_size,
                    seq_len=cfg.max_seq,
                )
                x = torch.from_numpy(xs).to(device, non_blocking=True)
                y = torch.from_numpy(ys).to(device, non_blocking=True)
                sync_ctx = (
                    model.no_sync()
                    if (is_ddp and micro < grad_accum - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with _autocast_ctx(dtype_name, device):
                        _, loss = model(x, targets=y)
                    scaled = loss / float(grad_accum)
                    if use_scaler:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                step_loss += float(loss.detach().item()) / float(grad_accum)

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip).item()
            )
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            if is_ddp:
                loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
                dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                step_loss = float(loss_t.item())

            last_loss = step_loss
            tokens_seen += tokens_per_step
            final_step = step

            if step - start_step + 1 == warmup_bench_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_bench_start = time.perf_counter()
                bench_tokens = 0
            elif t_bench_start is not None:
                bench_tokens += tokens_per_step

            if is_main and (
                step == start_step or step % log_every == 0 or step == end_step
            ):
                elapsed = time.perf_counter() - t_start
                session_tok = (step - start_step + 1) * tokens_per_step
                tok_s = session_tok / max(1e-6, elapsed)
                row = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": round(last_loss, 4),
                    "lr": round(cur_lr, 8),
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(elapsed, 2),
                }
                history.append(row)
                LOGGER.info("%s", row)

            if (
                is_main
                and heldout_streams
                and eval_every > 0
                and (step % eval_every == 0 or step == end_step)
            ):
                ev = _run_heldout_eval()
                eval_history.append(
                    {"step": step, "tokens_seen": tokens_seen, "domains": ev}
                )
                LOGGER.info("[eval step=%d] %s", step, ev)

            if (
                is_main
                and ckpt_every > 0
                and step % ckpt_every == 0
                and step != end_step
            ):
                save_lm_checkpoint(
                    out_dir,
                    filename="ckpt_latest.pt",
                    step=step,
                    tokens_seen=tokens_seen,
                    model_state=raw_model.state_dict(),
                    opt_state=optimizer.state_dict(),
                    scaler_state=scaler.state_dict() if use_scaler else None,
                    cfg=cfg,
                    meta={"preset": preset, "dtype": dtype_name, "seed": seed},
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_sec = time.perf_counter() - t_start
        steady_tok_s: float | None = None
        if t_bench_start is not None and bench_tokens > 0:
            steady_tok_s = bench_tokens / max(1e-6, time.perf_counter() - t_bench_start)
        session_tokens = max(0, (final_step - start_step + 1) * tokens_per_step)
        eff_tok_s = session_tokens / max(1e-6, wall_sec)
        bench_rate = steady_tok_s if steady_tok_s is not None else eff_tok_s
        implied_mfu = (
            round((flops_per_tok * bench_rate) / (peak_tflops * 1e12) * 100.0, 2)
            if peak_tflops and peak_tflops > 0
            else None
        )
        peak_vram_gib = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )

        summary: dict[str, Any] = {}
        if is_main:
            ckpt_meta = (
                save_lm_checkpoint(
                    out_dir,
                    filename="ckpt_final.pt",
                    step=final_step,
                    tokens_seen=tokens_seen,
                    model_state=raw_model.state_dict(),
                    opt_state=optimizer.state_dict(),
                    scaler_state=scaler.state_dict() if use_scaler else None,
                    cfg=cfg,
                    meta={"preset": preset, "dtype": dtype_name, "seed": seed},
                )
                if ckpt_every >= 0
                else None
            )
            summary = {
                "step": "orbit_lm_gpu_train",
                "git_commit": _git_rev(),
                "torch_version": torch.__version__,
                "cuda_or_hip": torch.version.hip or torch.version.cuda,
                "device_name": device_name,
                "world_size": world_size,
                "preset": preset,
                "arm": cfg.arm_name,
                "config": asdict(cfg),
                "config_hash": cfg.config_hash,
                "unique_params": actual_params,
                "unique_blocks": cfg.unique_blocks,
                "executed_blocks": cfg.executed_blocks,
                "est_flops_per_token_6nd": flops_per_tok,
                "dtype": dtype_name,
                "grad_checkpoint": grad_checkpoint,
                "adamw8bit": adamw8bit,
                "compiled": use_compile,
                "batch_size_per_gpu": batch_size,
                "grad_accum": grad_accum,
                "tokens_per_step": tokens_per_step,
                "seed": seed,
                "steps_target": steps,
                "stop_at_step": end_step,
                "start_step": start_step,
                "final_step": final_step,
                "tokens_seen": tokens_seen,
                "session_tokens": session_tokens,
                "wall_time_sec": round(wall_sec, 2),
                "tokens_per_sec": round(eff_tok_s, 1),
                "steady_tokens_per_sec": round(steady_tok_s, 1)
                if steady_tok_s is not None
                else None,
                "peak_tflops_assumed": peak_tflops,
                "implied_mfu_pct": implied_mfu,
                "peak_cuda_alloc_gib": peak_vram_gib,
                "final_train_loss": round(last_loss, 4)
                if last_loss == last_loss
                else None,
                "inputs": {
                    "train_shards": [
                        {"path": str(p), "sha256": sha256_file(p)}
                        for p in train_stream.paths
                    ],
                    "train_total_tokens": train_stream.total_tokens,
                    "heldout": {n: str(p) for n, p in heldout_specs},
                },
                "resumed_from": str(resume_path) if resume_path else None,
                "init_from": str(init_from_path) if init_from_path else None,
                "init_from_step": init_from_step,
                "init_from_tokens_seen": init_from_tokens_seen,
                "checkpoint": ckpt_meta,
                "history": history,
                "eval_history": eval_history,
            }
            metrics_path = out_dir / "metrics.json"
            metrics_path.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            LOGGER.info(
                "Wrote %s (tok/s=%.1f, steady=%.1f, mfu=%s%%, vram=%.3f GiB)",
                metrics_path,
                eff_tok_s,
                steady_tok_s or eff_tok_s,
                implied_mfu,
                peak_vram_gib,
            )
        return summary
    finally:
        _cleanup_ddp(is_ddp)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="350m", choices=sorted(PRESETS))
    parser.add_argument("--loop-count", type=int, default=1)
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--train-bin", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--heldout", action="append", default=[], help="NAME=PATH (repeatable)"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--adamw8bit", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument(
        "--ckpt-every",
        type=int,
        default=500,
        help="Intermediate save interval (0 disables intermediate, -1 disables final too)",
    )
    parser.add_argument("--warmup-bench-steps", type=int, default=5)
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Optional assumed hardware dense peak TFLOPS for implied MFU reporting (e.g. 130 for 2xT4)",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Continued pretraining: load model weights only (fresh optimizer/LR/cursor, cumulative tokens_seen)",
    )
    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
        help="Optional early stop step (<= --steps) keeping --steps for the cosine LR curve",
    )
    args = parser.parse_args()

    heldout_specs = [_parse_heldout_spec(raw) for raw in args.heldout]
    run_gpu_training(
        preset=args.preset,
        loop_count=args.loop_count,
        max_seq=args.max_seq,
        rope_theta=args.rope_theta,
        train_bins=args.train_bin,
        heldout_specs=heldout_specs,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        dtype_name=args.dtype,
        grad_checkpoint=args.grad_checkpoint,
        adamw8bit=args.adamw8bit,
        use_compile=args.compile,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        ckpt_every=args.ckpt_every,
        warmup_bench_steps=args.warmup_bench_steps,
        peak_tflops=args.peak_tflops,
        resume_path=args.resume,
        init_from_path=args.init_from,
        stop_at_step=args.stop_at_step,
    )


if __name__ == "__main__":
    main()
