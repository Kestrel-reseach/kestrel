#!/usr/bin/env python3
"""Lightweight LoRA (4 GB GPU-friendly) & full-FT SFT for orbit_lm_gpu checkpoints.

Fine-tunes any checkpoint saved by ``scripts/train_orbit_lm_gpu.py``
(``B1_modern`` or ``Orbit_fixed_L*``) using prompt-masked cross-entropy
(``-100`` on prompt and padding tokens) across:
  1. Disjoint synthetic reasoning/arithmetic pairs (``build_reasoning_examples``),
  2. Inline-context grounded QA + clean abstention pairs (``build_synthetic_sft_examples``),
  3. Starter chat/instruction pairs (``build_starter_chat_sft_examples``),
  4. Optional custom JSONL instruction/chat file (``--sft-jsonl``),
  5. Optional prose replay (``--corpus train.bin --prose-fraction``) to prevent forgetting.

By default uses pure-PyTorch LoRA (no ``peft`` dependency) on attention and MLP
projections (``q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj``),
keeping ``Kestrel-350M`` base weights frozen in FP16 (~0.70 GB) and training only
FP32 LoRA adapters (~1.2-1.6 GB VRAM on a 4 GB RTX 3050). On save, LoRA deltas
are merged cleanly back into standard ``orbit_lm_gpu`` weights so
``scripts/eval_orbit_lm_gpu.py`` loads ``ckpt_sft.pt`` with zero code changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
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
    OrbitLMConfig,
    ShardedBinStream,
    build_modern_lm_model,
    cosine_lr_schedule,
    count_expected_params,
    save_lm_checkpoint,
    sha256_file,
)
from kestrel.orbit_memory import (  # noqa: E402
    build_reasoning_examples,
    build_starter_chat_sft_examples,
    build_synthetic_sft_examples,
    encode_sft_pair,
    load_sft_records,
)
from kestrel.orbit_probes import assert_not_locked_path  # noqa: E402

LOGGER = logging.getLogger("sft_orbit_lm_gpu")
LORA_TARGET_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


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


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inject_lora_adapters(
    model: Any,
    *,
    rank: int,
    alpha: float,
    target_names: tuple[str, ...] = LORA_TARGET_NAMES,
) -> tuple[int, int]:
    """Wrap matching ``nn.Linear`` layers with pure-PyTorch FP32 LoRA adapters.

    Base parameters are frozen in-place; returns ``(num_wrapped, trainable_params)``.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if rank < 1:
        raise ValueError(f"lora_rank must be >= 1, got {rank}")
    if alpha <= 0.0:
        raise ValueError(f"lora_alpha must be > 0, got {alpha}")

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.rank = rank
            self.scale = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(
                    (rank, base.in_features),
                    dtype=torch.float32,
                    device=base.weight.device,
                )
            )
            self.lora_b = nn.Parameter(
                torch.zeros(
                    (base.out_features, rank),
                    dtype=torch.float32,
                    device=base.weight.device,
                )
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
            return base_out + delta.to(base_out.dtype)

        def merged_weight(self) -> torch.Tensor:
            w = self.base.weight.float() + (self.lora_b @ self.lora_a) * self.scale
            return w.to(self.base.weight.dtype)

    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = 0
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child))
                wrapped += 1

    if wrapped == 0:
        raise ValueError(f"No nn.Linear modules matched LoRA targets: {target_names}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


def export_merged_state_dict(model: Any) -> dict[str, Any]:
    """Return a clean standard ``orbit_lm_gpu`` state_dict with any LoRA deltas merged."""
    import torch

    merged: dict[str, Any] = {}
    handled_prefixes: set[str] = set()
    with torch.no_grad():
        for name, mod in model.named_modules():
            if hasattr(mod, "merged_weight") and hasattr(mod, "base"):
                key = f"{name}.weight" if name else "weight"
                merged[key] = mod.merged_weight().detach().cpu().clone()
                handled_prefixes.add(f"{name}." if name else "")
        for key, tensor in model.state_dict().items():
            if any(key.startswith(pref) for pref in handled_prefixes):
                continue
            merged[key] = tensor.detach().cpu().clone()
    return merged


def build_inline_sft_dataset(
    *,
    bpe: Any,
    train_seq_len: int,
    synthetic_facts: int,
    synthetic_abstentions: int,
    starter_chat_items: int,
    reasoning_items: int,
    reasoning_deep_fraction: float,
    sft_jsonl: Path | None,
    abstention_answer: str,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, int]]:
    """Build encoded (x, y) prompt-masked SFT pairs across all enabled slices."""
    encode_fn = lambda s: list(bpe.encode(s).ids)  # noqa: E731
    records: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    if synthetic_facts > 0 or synthetic_abstentions > 0:
        bank_facts, syn_examples = build_synthetic_sft_examples(
            seed=seed,
            n_facts=synthetic_facts,
            n_abstention=synthetic_abstentions,
            abstention_answer=abstention_answer,
        )
        # Format grounded examples with inline fact context (pure-LM RAG training).
        fact_by_idx = {i: f for i, f in enumerate(bank_facts)}
        for idx, ex in enumerate(syn_examples):
            q_line = ex["prompt"].strip()
            if not q_line.lower().startswith("question:"):
                q_line = f"Question: {q_line}"
            if idx < len(bank_facts):
                prompt = f"Context: {fact_by_idx[idx].fact_text}\n{q_line}"
            else:
                prompt = f"Context: (no matching record)\n{q_line}"
            records.append(
                {
                    "prompt": prompt,
                    "response": ex["response"],
                    "source": ex.get("source", "synthetic_sft"),
                }
            )
        counts["synthetic_grounded"] = len(bank_facts)
        counts["synthetic_abstention"] = len(syn_examples) - len(bank_facts)

    if starter_chat_items > 0:
        chat = build_starter_chat_sft_examples(
            seed=seed + 100, count=starter_chat_items
        )
        records.extend(chat)
        counts["starter_chat"] = len(chat)

    if reasoning_items > 0:
        rs = build_reasoning_examples(
            seed=seed + 200,
            count=reasoning_items,
            deep_fraction=reasoning_deep_fraction,
        )
        records.extend(rs)
        counts["reasoning"] = len(rs)

    if sft_jsonl is not None:
        custom = load_sft_records(sft_jsonl)
        records.extend(custom)
        counts["custom_jsonl"] = len(custom)

    if not records:
        raise ValueError("SFT dataset is empty; enable at least one data source")

    encoded: list[tuple[np.ndarray, np.ndarray]] = []
    skipped_too_long = 0
    for rec in records:
        try:
            xs, ys = encode_sft_pair(
                rec["prompt"],
                rec["response"],
                encode_fn,
                max_seq=train_seq_len,
                pad_id=0,
            )
        except ValueError:
            skipped_too_long += 1
            continue
        encoded.append((np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)))
    if not encoded:
        raise ValueError("All SFT examples exceeded train_seq_len")
    counts["encoded_total"] = len(encoded)
    counts["skipped_too_long"] = skipped_too_long
    return encoded, counts


def run_sft_lm_gpu(
    *,
    ckpt_path: Path,
    tokenizer_path: Path,
    out_dir: Path,
    corpus_path: Path | None,
    sft_jsonl: Path | None,
    steps: int,
    batch_size: int,
    grad_accum: int,
    train_seq_len: int,
    learning_rate: float,
    min_lr_ratio: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    prose_fraction: float,
    synthetic_facts: int,
    synthetic_abstentions: int,
    starter_chat_items: int,
    reasoning_items: int,
    reasoning_deep_fraction: float,
    abstention_answer: str,
    lora_rank: int,
    lora_alpha: float,
    full_ft: bool,
    fp16: bool,
    bf16: bool,
    cpu: bool,
    seed: int,
    log_every: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    assert_not_locked_path(ckpt_path)
    assert_not_locked_path(tokenizer_path)
    if corpus_path is not None:
        assert_not_locked_path(corpus_path)
    if sft_jsonl is not None:
        assert_not_locked_path(sft_jsonl)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing base checkpoint: {ckpt_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer: {tokenizer_path}")
    if fp16 and bf16:
        raise ValueError("Specify at most one of --fp16 or --bf16")
    if not (0.0 <= prose_fraction < 1.0):
        raise ValueError(f"prose_fraction must be in [0, 1), got {prose_fraction}")
    if prose_fraction > 0.0 and corpus_path is None:
        raise ValueError("--corpus is required when --prose-fraction > 0")
    if steps < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("steps, batch_size, and grad_accum must be >= 1")

    _seed_everything(seed)
    bpe = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(bpe.get_vocab_size())

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Malformed checkpoint payload in {ckpt_path}")
    cfg = OrbitLMConfig(**ckpt["config"])
    cfg.validate()
    if cfg.vocab != vocab_size:
        raise ValueError(f"Vocab mismatch: ckpt={cfg.vocab} vs tokenizer={vocab_size}")
    if "config_hash" in ckpt and ckpt["config_hash"] != cfg.config_hash:
        raise ValueError(
            f"config_hash mismatch: stored={ckpt['config_hash'][:12]} "
            f"vs computed={cfg.config_hash[:12]}"
        )
    if train_seq_len < 8 or train_seq_len > cfg.max_seq:
        raise ValueError(
            f"train_seq_len={train_seq_len} must be in [8, max_seq={cfg.max_seq}]"
        )

    device = (
        torch.device("cpu")
        if (cpu or not torch.cuda.is_available())
        else torch.device("cuda")
    )
    weight_dtype = torch.float32
    if device.type == "cuda" and not full_ft:
        if fp16:
            weight_dtype = torch.float16
        elif bf16:
            weight_dtype = torch.bfloat16

    encoded_sft, dataset_counts = build_inline_sft_dataset(
        bpe=bpe,
        train_seq_len=train_seq_len,
        synthetic_facts=synthetic_facts,
        synthetic_abstentions=synthetic_abstentions,
        starter_chat_items=starter_chat_items,
        reasoning_items=reasoning_items,
        reasoning_deep_fraction=reasoning_deep_fraction,
        sft_jsonl=sft_jsonl,
        abstention_answer=abstention_answer,
        seed=seed,
    )
    prose_stream = (
        ShardedBinStream([corpus_path], vocab_size=cfg.vocab)
        if (corpus_path is not None and prose_fraction > 0.0)
        else None
    )

    model = build_modern_lm_model(cfg, grad_checkpoint=False)
    model.load_state_dict(ckpt["model"])
    actual_params = sum(p.numel() for p in model.parameters())
    expected_params = count_expected_params(cfg)
    if actual_params != expected_params:
        raise RuntimeError(
            f"Param mismatch: actual={actual_params} vs expected={expected_params}"
        )
    model = model.to(device=device, dtype=weight_dtype)

    lora_wrapped = 0
    if not full_ft:
        lora_wrapped, trainable_params = inject_lora_adapters(
            model, rank=lora_rank, alpha=lora_alpha
        )
    else:
        trainable_params = actual_params

    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        opt_params,
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    use_scaler = device.type == "cuda" and full_ft and fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rng = random.Random(seed)
    order = list(range(len(encoded_sft)))
    rng.shuffle(order)
    sft_ptr = 0
    prose_cursor = 0

    def _next_batch() -> tuple[np.ndarray, np.ndarray]:
        nonlocal sft_ptr, prose_cursor
        xs = np.empty((batch_size, train_seq_len), dtype=np.int64)
        ys = np.empty((batch_size, train_seq_len), dtype=np.int64)
        for bi in range(batch_size):
            if prose_stream is not None and rng.random() < prose_fraction:
                px, py = prose_stream.get_batch(
                    cursor_idx=prose_cursor, batch_size=1, seq_len=train_seq_len
                )
                prose_cursor += 1
                xs[bi] = px[0]
                ys[bi] = py[0]
            else:
                if sft_ptr >= len(order):
                    rng.shuffle(order)
                    sft_ptr = 0
                idx = order[sft_ptr]
                sft_ptr += 1
                xs[bi], ys[bi] = encoded_sft[idx]
        return xs, ys

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    last_loss = float("nan")

    for step in range(1, steps + 1):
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
        for _ in range(grad_accum):
            xs_np, ys_np = _next_batch()
            x = torch.from_numpy(xs_np).to(device)
            y = torch.from_numpy(ys_np).to(device)
            amp_ctx = (
                torch.amp.autocast(
                    "cuda", dtype=torch.float16 if fp16 else torch.bfloat16
                )
                if (device.type == "cuda" and full_ft and (fp16 or bf16))
                else _null_ctx()
            )
            with amp_ctx:
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab),
                    y.reshape(-1),
                    ignore_index=-100,
                )
            scaled = loss / float(grad_accum)
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += float(loss.detach().item()) / float(grad_accum)

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(opt_params, grad_clip).item())
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        last_loss = step_loss
        if step == 1 or step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "lr": round(cur_lr, 8),
                "sft_ce": round(last_loss, 4),
                "grad_norm": round(grad_norm, 4),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            history.append(row)
            LOGGER.info("%s", row)

    wall_sec = time.perf_counter() - t0
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    merged_state = export_merged_state_dict(model)
    # Double-check saved tensor count/shapes match standard un-wrapped model exactly.
    ref_keys = set(ckpt["model"].keys())
    if set(merged_state.keys()) != ref_keys:
        missing = sorted(ref_keys - set(merged_state.keys()))
        extra = sorted(set(merged_state.keys()) - ref_keys)
        raise RuntimeError(
            f"Merged state_dict mismatch: missing={missing} extra={extra}"
        )

    ckpt_meta = save_lm_checkpoint(
        out_dir,
        filename="ckpt_sft.pt",
        step=int(ckpt.get("step", 0)),
        tokens_seen=int(ckpt.get("tokens_seen", 0)),
        model_state=merged_state,
        opt_state={},
        scaler_state=None,
        cfg=cfg,
        meta={
            "sft_method": "full_ft" if full_ft else "lora_merged",
            "lora_rank": None if full_ft else lora_rank,
            "lora_alpha": None if full_ft else lora_alpha,
            "base_ckpt_sha256": sha256_file(ckpt_path),
            "sft_steps": steps,
            "seed": seed,
        },
    )

    cfg_payload = {
        "method": "full_ft" if full_ft else "lora",
        "lora_rank": None if full_ft else lora_rank,
        "lora_alpha": None if full_ft else lora_alpha,
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "train_seq_len": train_seq_len,
        "learning_rate": learning_rate,
        "min_lr_ratio": min_lr_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "prose_fraction": prose_fraction,
        "synthetic_facts": synthetic_facts,
        "synthetic_abstentions": synthetic_abstentions,
        "starter_chat_items": starter_chat_items,
        "reasoning_items": reasoning_items,
        "reasoning_deep_fraction": reasoning_deep_fraction,
        "abstention_answer": abstention_answer,
        "seed": seed,
    }
    summary = {
        "step": "sft_orbit_lm_gpu",
        "git_commit": _git_rev(),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
        "arm": cfg.arm_name,
        "model_config": asdict(cfg),
        "model_config_hash": cfg.config_hash,
        "sft_config": cfg_payload,
        "sft_config_hash": hashlib.sha256(
            json.dumps(cfg_payload, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "unique_params": actual_params,
        "trainable_params": trainable_params,
        "lora_wrapped_layers": lora_wrapped,
        "dataset_counts": dataset_counts,
        "wall_time_sec": round(wall_sec, 2),
        "peak_cuda_alloc_gib": peak_vram_gib,
        "final_sft_ce": round(last_loss, 4) if last_loss == last_loss else None,
        "inputs": {
            "base_ckpt": str(ckpt_path),
            "base_ckpt_sha256": sha256_file(ckpt_path),
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "corpus": str(corpus_path) if corpus_path else None,
        },
        "checkpoint": ckpt_meta,
        "history": history,
    }
    summary_path = out_dir / "sft_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Wrote %s (trainable=%d/%d, wall=%.2fs, vram=%.3f GiB)",
        summary_path,
        trainable_params,
        actual_params,
        wall_sec,
        peak_vram_gib,
    )
    return summary


def _null_ctx() -> Any:
    import contextlib

    return contextlib.nullcontext()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--sft-jsonl", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--prose-fraction", type=float, default=0.25)
    parser.add_argument("--synthetic-facts", type=int, default=600)
    parser.add_argument("--synthetic-abstentions", type=int, default=200)
    parser.add_argument("--starter-chat-items", type=int, default=200)
    parser.add_argument("--reasoning-items", type=int, default=800)
    parser.add_argument("--reasoning-deep-fraction", type=float, default=0.4)
    parser.add_argument("--abstention-answer", type=str, default="Unknown")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--full-ft", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    run_sft_lm_gpu(
        ckpt_path=args.ckpt,
        tokenizer_path=args.bpe_tokenizer,
        out_dir=args.out_dir,
        corpus_path=args.corpus,
        sft_jsonl=args.sft_jsonl,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        train_seq_len=args.seq_len,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        prose_fraction=args.prose_fraction,
        synthetic_facts=args.synthetic_facts,
        synthetic_abstentions=args.synthetic_abstentions,
        starter_chat_items=args.starter_chat_items,
        reasoning_items=args.reasoning_items,
        reasoning_deep_fraction=args.reasoning_deep_fraction,
        abstention_answer=args.abstention_answer,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        full_ft=args.full_ft,
        fp16=args.fp16,
        bf16=args.bf16,
        cpu=args.cpu,
        seed=args.seed,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
