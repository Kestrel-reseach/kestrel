#!/usr/bin/env python3
"""Lightweight RAG & Chat SFT fine-tuning for Orbit-Memory checkpoints.

Fine-tunes a saved Orbit-Memory / O2 / B1_retrieval base checkpoint using prompt-
masked cross-entropy (-100 on prompt & padding tokens) across:
  1. Disjoint synthetic grounded-RAG + natural paraphrase + abstention pairs,
  2. Optional custom JSONL instruction/chat/context examples (--sft-jsonl),
  3. Optional prose replay (--corpus --prose-fraction) to preserve fluency.

Never mutates the input checkpoint; writes a new ckpt_sft.pt plus sft_summary.json
and optionally reports before/after 3-slice Hard-RAG stress metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.knowledge_store import Chunk  # noqa: E402
from kestrel.orbit_memory import (  # noqa: E402
    HALT_MODES,
    VARIANTS,
    FastMemoryIndex,
    SyntheticFact,
    build_reasoning_examples,
    build_starter_chat_sft_examples,
    build_synthetic_sft_examples,
    encode_sft_pair,
    load_sft_records,
    math_is_finite,
)
from kestrel.orbit_probes import assert_not_locked_path  # noqa: E402
from scripts.eval_orbit_memory import (  # noqa: E402
    _autocast_ctx,
    load_orbit_memory_checkpoint,
    score_loaded_model_on_rag_stress,
    score_loaded_model_on_reasoning_suite,
)
from scripts.eval_orbit_probes import _sha256_file  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_orbit_memory import (  # noqa: E402
    _atomic_torch_save,
    _load_corpus_tokens_and_snippets,
    _sample_mixed_batch,
)


def _build_sft_memory_index(
    *,
    tokenizer: Any,
    mem_len: int,
    bank_facts: list[SyntheticFact],
    custom_records: list[dict[str, str]],
    corpus_snippets: list[str],
    store_dir: Path | None = None,
) -> FastMemoryIndex:
    chunks: list[Chunk] = []
    token_ids: list[list[int]] = []

    def _add(chunk_id: str, text: str, source: str) -> None:
        chunks.append(Chunk(chunk_id=chunk_id, text=text, source=source))
        token_ids.append([int(i) for i in tokenizer.encode(text).ids])

    for fact in bank_facts:
        _add(fact.fact_id, fact.fact_text, fact.split)
    for idx, rec in enumerate(custom_records):
        ctx = rec.get("context")
        if ctx:
            _add(f"sft_ctx_{idx:05d}", ctx, rec.get("source", "jsonl_sft"))
    for idx, snippet in enumerate(corpus_snippets):
        _add(f"corpus_{idx:05d}", snippet, "corpus")

    if not chunks:
        _add("empty", "context", "empty")

    if store_dir is None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            return FastMemoryIndex(
                store_dir=Path(tmp_dir) / "sft_store",
                chunks=chunks,
                chunk_token_ids=token_ids,
                mem_len=mem_len,
                build_store=False,
            )
    return FastMemoryIndex(
        store_dir=store_dir,
        chunks=chunks,
        chunk_token_ids=token_ids,
        mem_len=mem_len,
        build_store=True,
    )


def _prepare_encoded_sft_pool(
    *,
    examples: list[dict[str, str]],
    tokenizer: Any,
    seq_len: int,
) -> list[dict[str, Any]]:
    def encode_fn(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text).ids]

    pool: list[dict[str, Any]] = []
    for ex in examples:
        xs, ys = encode_sft_pair(
            ex["prompt"], ex["response"], encode_fn, max_seq=seq_len
        )
        pool.append(
            {
                "xs": xs,
                "ys": ys,
                "query": ex["prompt"],
                "source": ex.get("source", ""),
                "relation": ex.get("relation", ""),
            }
        )
    if not pool:
        raise ValueError("Encoded SFT pool is empty")
    return pool


def _compute_sft_lr(
    *,
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def run_orbit_memory_sft(
    *,
    ckpt_path: Path,
    bpe_tokenizer: Path,
    out_dir: Path,
    variant: str | None = None,
    sft_jsonl: Path | None = None,
    corpus_path: Path | None = None,
    steps: int = 400,
    batch_size: int = 2,
    seq_len: int | None = None,
    mem_len: int = 24,
    learning_rate: float = 5e-5,
    min_lr_ratio: float = 0.1,
    warmup_steps: int | None = None,
    grad_clip: float = 1.0,
    lambda_loop: float = 0.003,
    lambda_mem: float = 0.0008,
    halt_mode: str = "linear",
    halt_loss_eps: float = 0.02,
    halt_bce_weight: float = 0.5,
    continue_weight: float = 1.0,
    prompt_halt_weight: float = 0.5,
    deep_loop_prob: float = 0.5,
    prose_fraction: float = 0.0,
    hard_neg_fraction: float = 0.5,
    synthetic_facts: int = 400,
    synthetic_abstentions: int = 200,
    starter_chat_items: int = 0,
    reasoning_items: int = 0,
    reasoning_deep_fraction: float = 0.5,
    abstention_answer: str = "Unknown",
    retrieval_gate: bool = False,
    seed: int = 20260401,
    d_model: int | None = None,
    d_ff: int | None = None,
    n_layers: int | None = None,
    n_heads: int | None = None,
    loop_count: int | None = None,
    fp16: bool = False,
    bf16: bool = False,
    grad_checkpoint: bool = False,
    log_every: int = 50,
    eval_rag_stress: bool = False,
    rag_eval_limit: int | None = None,
    n_matched_eval: int = 100,
    n_paraphrase_eval: int = 100,
    n_abstention_eval: int = 100,
    rag_seed: int = 20260301,
    eval_reasoning: bool = False,
    n_reasoning_eval: int = 100,
    reasoning_seed: int = 20260701,
) -> dict[str, Any]:
    """Fine-tune an Orbit-Memory checkpoint with prompt-masked RAG + chat SFT."""
    import torch
    import torch.nn.functional as F

    assert_not_locked_path(ckpt_path)
    assert_not_locked_path(bpe_tokenizer)
    assert_not_locked_path(out_dir)
    if sft_jsonl is not None:
        assert_not_locked_path(sft_jsonl)
    if corpus_path is not None:
        assert_not_locked_path(corpus_path)
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be >= 1")
    if not (0.0 <= prose_fraction < 1.0):
        raise ValueError(f"prose_fraction must be in [0, 1), got {prose_fraction}")
    if not (0.0 <= hard_neg_fraction <= 1.0):
        raise ValueError(
            f"hard_neg_fraction must be in [0, 1], got {hard_neg_fraction}"
        )
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if grad_clip < 0.0:
        raise ValueError(f"grad_clip must be >= 0, got {grad_clip}")
    if starter_chat_items < 0:
        raise ValueError(f"starter_chat_items must be >= 0, got {starter_chat_items}")
    if reasoning_items < 0:
        raise ValueError(f"reasoning_items must be >= 0, got {reasoning_items}")
    if not (0.0 <= reasoning_deep_fraction <= 1.0):
        raise ValueError(
            f"reasoning_deep_fraction must be in [0, 1], got {reasoning_deep_fraction}"
        )
    if halt_mode not in HALT_MODES:
        raise ValueError(f"Unknown halt_mode {halt_mode!r}; expected {HALT_MODES}")
    if halt_loss_eps < 0.0:
        raise ValueError(f"halt_loss_eps must be >= 0, got {halt_loss_eps}")
    if halt_bce_weight < 0.0:
        raise ValueError(f"halt_bce_weight must be >= 0, got {halt_bce_weight}")
    if continue_weight <= 0.0:
        raise ValueError(f"continue_weight must be > 0, got {continue_weight}")
    if prompt_halt_weight < 0.0:
        raise ValueError(f"prompt_halt_weight must be >= 0, got {prompt_halt_weight}")
    if not (0.0 <= deep_loop_prob <= 1.0):
        raise ValueError(f"deep_loop_prob must be in [0, 1], got {deep_loop_prob}")
    if prose_fraction > 0.0 and corpus_path is None:
        raise ValueError("--corpus is required when --prose-fraction > 0")
    if (
        sft_jsonl is None
        and synthetic_facts
        + synthetic_abstentions
        + starter_chat_items
        + reasoning_items
        == 0
    ):
        raise ValueError("Provide --sft-jsonl or positive synthetic SFT counts")

    model, bpe, cfg, eff_variant, base_step, device, device_name = (
        load_orbit_memory_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=bpe_tokenizer,
            variant=variant,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            n_heads=n_heads,
            loop_count=loop_count,
            bf16=bf16,
            fp16=fp16,
            use_checkpoint=grad_checkpoint,
        )
    )
    model.halt_mode = halt_mode
    model.halt_norm = halt_mode == "loss_gated"
    model.halt_loss_eps = halt_loss_eps
    model.continue_weight = continue_weight
    model.prompt_halt_weight = prompt_halt_weight
    model.deep_loop_prob = deep_loop_prob

    train_seq_len = cfg.max_seq if seq_len is None else int(seq_len)
    if train_seq_len < 8 or train_seq_len > cfg.max_seq:
        raise ValueError(
            f"SFT seq_len={train_seq_len} must be in [8, ckpt.max_seq={cfg.max_seq}]"
        )

    rng = random.Random(seed)
    torch.manual_seed(seed)
    has_cuda = device.startswith("cuda")
    if has_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    bank_facts: list[SyntheticFact] = []
    examples: list[dict[str, str]] = []
    if synthetic_facts + synthetic_abstentions > 0:
        bank_facts, synth_examples = build_synthetic_sft_examples(
            seed=seed,
            n_facts=synthetic_facts,
            n_abstention=synthetic_abstentions,
            abstention_answer=abstention_answer,
        )
        examples.extend(synth_examples)

    if starter_chat_items > 0:
        examples.extend(
            build_starter_chat_sft_examples(seed=seed + 17, count=starter_chat_items)
        )

    if reasoning_items > 0:
        examples.extend(
            build_reasoning_examples(
                seed=seed + 31,
                count=reasoning_items,
                deep_fraction=reasoning_deep_fraction,
            )
        )

    custom_records: list[dict[str, str]] = []
    if sft_jsonl is not None:
        custom_records = load_sft_records(sft_jsonl)
        examples.extend(custom_records)

    corpus_tokens: Any = None
    corpus_snippets: list[str] = []
    if corpus_path is not None:
        corpus_tokens, corpus_snippets = _load_corpus_tokens_and_snippets(
            corpus_path, bpe, max_corpus_chunks=1500
        )
        if prose_fraction > 0.0 and len(corpus_tokens) <= train_seq_len + 1:
            raise ValueError(
                f"Corpus too short ({len(corpus_tokens)} tokens) for seq_len={train_seq_len}"
            )

    mem_index = _build_sft_memory_index(
        tokenizer=bpe,
        mem_len=mem_len,
        bank_facts=bank_facts,
        custom_records=custom_records,
        corpus_snippets=corpus_snippets,
        store_dir=None,
    )
    hard_neg_by_rel: dict[str, list[list[int]]] = defaultdict(list)
    for fact_idx, fact in enumerate(bank_facts):
        hard_neg_by_rel[fact.relation].append(mem_index.padded_token_ids[fact_idx])
    sft_pool = _prepare_encoded_sft_pool(
        examples=examples, tokenizer=bpe, seq_len=train_seq_len
    )

    rag_before: dict[str, Any] | None = None
    if eval_rag_stress:
        rag_before = score_loaded_model_on_rag_stress(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            variant=eff_variant,
            device=device,
            corpus_path=corpus_path,
            mem_len=mem_len,
            n_matched=n_matched_eval,
            n_paraphrase=n_paraphrase_eval,
            n_abstention=n_abstention_eval,
            rag_seed=rag_seed,
            abstention_answer=abstention_answer,
            retrieval_gate=retrieval_gate,
            bf16=bf16,
            fp16=fp16,
            limit=rag_eval_limit,
        )

    reasoning_before: dict[str, Any] | None = None
    if eval_reasoning:
        reasoning_before = score_loaded_model_on_reasoning_suite(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            variant=eff_variant,
            device=device,
            mem_len=mem_len,
            n_shallow=n_reasoning_eval,
            n_deep=n_reasoning_eval,
            reasoning_seed=reasoning_seed,
            retrieval_gate=retrieval_gate,
            bf16=bf16,
            fp16=fp16,
        )

    use_fp16 = bool(fp16 and has_cuda)
    use_bf16 = bool(bf16 and has_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    autocast_ctx = _autocast_ctx(bf16=use_bf16, fp16=use_fp16, device=device)
    eff_warmup = (
        min(100, max(1, steps // 10)) if warmup_steps is None else int(warmup_steps)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        step_lr = _compute_sft_lr(
            step=step,
            total_steps=steps,
            base_lr=learning_rate,
            warmup_steps=eff_warmup,
            min_lr_ratio=min_lr_ratio,
        )
        for pg in opt.param_groups:
            pg["lr"] = step_lr

        xs_list: list[list[int]] = []
        ys_list: list[list[int]] = []
        queries: list[str] = []
        override_mem: dict[int, list[int]] = {}
        for batch_i in range(batch_size):
            if corpus_tokens is not None and rng.random() < prose_fraction:
                px, py, _ = _sample_mixed_batch(
                    corpus_tokens=corpus_tokens,
                    seen_facts=[],
                    tokenizer=bpe,
                    mem_index=mem_index,
                    batch_size=1,
                    seq_len=train_seq_len,
                    fact_fraction=0.0,
                    rng=rng,
                    device="cpu",
                )
                xs_list.append([int(v) for v in px[0].tolist()])
                ys_list.append([int(v) for v in py[0].tolist()])
                prefix_ids = xs_list[-1][: min(64, len(xs_list[-1]))]
                queries.append(bpe.decode(prefix_ids) or "context")
            else:
                item = rng.choice(sft_pool)
                xs_list.append(item["xs"])
                ys_list.append(item["ys"])
                queries.append(item["query"])
                if (
                    item["source"] == "synthetic_sft_abstention"
                    and item["relation"] in hard_neg_by_rel
                    and rng.random() < hard_neg_fraction
                ):
                    override_mem[batch_i] = rng.choice(
                        hard_neg_by_rel[item["relation"]]
                    )

        mem_ids = mem_index.lookup_token_ids(queries, confidence_gate=retrieval_gate)
        for batch_i, hn_ids in override_mem.items():
            mem_ids[batch_i] = hn_ids
        xs_t = torch.tensor(xs_list, dtype=torch.long, device=device)
        ys_t = torch.tensor(ys_list, dtype=torch.long, device=device)
        mem_t = torch.tensor(mem_ids, dtype=torch.long, device=device)

        with autocast_ctx:
            logits, stats = model(xs_t, mem_idx=mem_t, targets=ys_t)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, cfg.vocab), ys_t.reshape(-1), ignore_index=-100
            )
            loss = ce_loss + lambda_mem * stats["mem_reg"]
            if halt_mode == "loss_gated":
                loss = loss + halt_bce_weight * stats["halt_loss"]
            else:
                loss = loss + lambda_loop * stats["loop_reg"]

        if not math_is_finite(float(loss.item())):
            raise RuntimeError(f"SFT diverged at step {step}: loss={loss.item()}")

        opt.zero_grad()
        if use_fp16:
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        if step == 1 or (log_every > 0 and step % log_every == 0) or step == steps:
            row = {
                "step": step,
                "lr": round(step_lr, 8),
                "sft_ce": round(float(ce_loss.item()), 4),
                "mean_loops": round(float(stats["mean_loops"].item()), 4),
                "mem_gate": round(float(stats["mean_mem_gate"].item()), 4),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            if halt_mode == "loss_gated":
                row["halt_loss"] = round(float(stats["halt_loss"].item()), 4)
                row["step_drop"] = round(float(stats["mean_step_loss_drop"].item()), 4)
                row["cont_rate"] = round(float(stats["halt_continue_rate"].item()), 4)
            history.append(row)
            print(row, flush=True)

    wall_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if has_cuda else 0.0
    )

    rag_after: dict[str, Any] | None = None
    if eval_rag_stress:
        rag_after = score_loaded_model_on_rag_stress(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            variant=eff_variant,
            device=device,
            corpus_path=corpus_path,
            mem_len=mem_len,
            n_matched=n_matched_eval,
            n_paraphrase=n_paraphrase_eval,
            n_abstention=n_abstention_eval,
            rag_seed=rag_seed,
            abstention_answer=abstention_answer,
            retrieval_gate=retrieval_gate,
            bf16=bf16,
            fp16=fp16,
            limit=rag_eval_limit,
        )

    reasoning_after: dict[str, Any] | None = None
    if eval_reasoning:
        reasoning_after = score_loaded_model_on_reasoning_suite(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            variant=eff_variant,
            device=device,
            mem_len=mem_len,
            n_shallow=n_reasoning_eval,
            n_deep=n_reasoning_eval,
            reasoning_seed=reasoning_seed,
            retrieval_gate=retrieval_gate,
            bf16=bf16,
            fp16=fp16,
        )

    config_payload = {
        "variant": eff_variant,
        "vocab": cfg.vocab,
        "d_model": cfg.d_model,
        "d_ff": cfg.d_ff,
        "n_layers": cfg.n_layers_total,
        "n_heads": cfg.n_heads,
        "loop_count": cfg.loop_count,
        "seq_len": cfg.max_seq,
        "arch": str(model.arch),
        "n_kv_heads": int(model.n_kv_heads),
        "rope_theta": float(model.rope_theta),
        "train_seq_len": train_seq_len,
        "mem_len": mem_len,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "min_lr_ratio": min_lr_ratio,
        "warmup_steps": eff_warmup,
        "grad_clip": grad_clip,
        "lambda_loop": lambda_loop,
        "lambda_mem": lambda_mem,
        "halt_mode": halt_mode,
        "halt_norm": bool(model.halt_norm),
        "halt_loss_eps": halt_loss_eps,
        "halt_bce_weight": halt_bce_weight,
        "continue_weight": continue_weight,
        "prompt_halt_weight": prompt_halt_weight,
        "deep_loop_prob": deep_loop_prob,
        "prose_fraction": prose_fraction,
        "hard_neg_fraction": hard_neg_fraction,
        "synthetic_facts": synthetic_facts,
        "synthetic_abstentions": synthetic_abstentions,
        "starter_chat_items": starter_chat_items,
        "reasoning_items": reasoning_items,
        "reasoning_deep_fraction": reasoning_deep_fraction,
        "custom_jsonl_records": len(custom_records),
        "abstention_answer": abstention_answer,
        "retrieval_gate": retrieval_gate,
        "seed": seed,
    }
    config_hash = hashlib.sha256(
        json.dumps(config_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    sft_ckpt_path = out_dir / "ckpt_sft.pt"
    _atomic_torch_save(
        {
            "step": (base_step or 0) + steps,
            "sft_steps": steps,
            "model": model.state_dict(),
            "config": config_payload,
            "config_hash": config_hash,
            "base_ckpt_sha256": _sha256_file(ckpt_path),
            "git_commit": _git_rev(REPO_ROOT),
        },
        sft_ckpt_path,
    )

    summary = {
        "step": "orbit_memory_sft",
        "git_commit": _git_rev(REPO_ROOT),
        "config_hash": config_hash,
        "device": device,
        "device_name": device_name,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "grad_checkpoint": grad_checkpoint,
        "wall_time_sec": wall_sec,
        "peak_cuda_alloc_gib": peak_vram_gib,
        "inputs": {
            "base_ckpt": str(ckpt_path),
            "base_ckpt_sha256": _sha256_file(ckpt_path),
            "base_step": base_step,
            "tokenizer": str(bpe_tokenizer),
            "tokenizer_sha256": _sha256_file(bpe_tokenizer),
            "sft_jsonl": str(sft_jsonl) if sft_jsonl is not None else None,
            "corpus": str(corpus_path) if corpus_path is not None else None,
        },
        "outputs": {
            "ckpt_sft": str(sft_ckpt_path),
            "ckpt_sft_sha256": _sha256_file(sft_ckpt_path),
        },
        "config": config_payload,
        "history": history,
        "rag_stress_before": rag_before,
        "rag_stress_after": rag_after,
        "reasoning_before": reasoning_before,
        "reasoning_after": reasoning_after,
    }
    summary_path = out_dir / "sft_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--variant", default=None, choices=VARIANTS)
    parser.add_argument("--sft-jsonl", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--mem-len", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-loop", type=float, default=0.003)
    parser.add_argument("--lambda-mem", type=float, default=0.0008)
    parser.add_argument("--halt-mode", default="linear", choices=HALT_MODES)
    parser.add_argument("--halt-loss-eps", type=float, default=0.02)
    parser.add_argument("--halt-bce-weight", type=float, default=0.5)
    parser.add_argument("--continue-weight", type=float, default=1.0)
    parser.add_argument("--prompt-halt-weight", type=float, default=0.5)
    parser.add_argument("--deep-loop-prob", type=float, default=0.5)
    parser.add_argument("--prose-fraction", type=float, default=0.0)
    parser.add_argument("--hard-neg-fraction", type=float, default=0.5)
    parser.add_argument("--synthetic-facts", type=int, default=400)
    parser.add_argument("--synthetic-abstentions", type=int, default=200)
    parser.add_argument("--starter-chat-items", type=int, default=0)
    parser.add_argument("--reasoning-items", type=int, default=0)
    parser.add_argument("--reasoning-deep-fraction", type=float, default=0.5)
    parser.add_argument("--abstention-answer", default="Unknown")
    parser.add_argument("--retrieval-gate", action="store_true")
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--loop-count", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-rag-stress", action="store_true")
    parser.add_argument("--rag-eval-limit", type=int, default=None)
    parser.add_argument("--n-matched-eval", type=int, default=100)
    parser.add_argument("--n-paraphrase-eval", type=int, default=100)
    parser.add_argument("--n-abstention-eval", type=int, default=100)
    parser.add_argument("--rag-seed", type=int, default=20260301)
    parser.add_argument("--eval-reasoning", action="store_true")
    parser.add_argument("--n-reasoning-eval", type=int, default=100)
    parser.add_argument("--reasoning-seed", type=int, default=20260701)
    args = parser.parse_args()

    out_dir = args.out_dir or (_private_dir() / "orbit_memory_sft")
    summary = run_orbit_memory_sft(
        ckpt_path=args.ckpt,
        bpe_tokenizer=args.bpe_tokenizer,
        out_dir=out_dir,
        variant=args.variant,
        sft_jsonl=args.sft_jsonl,
        corpus_path=args.corpus,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        mem_len=args.mem_len,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        lambda_loop=args.lambda_loop,
        lambda_mem=args.lambda_mem,
        halt_mode=args.halt_mode,
        halt_loss_eps=args.halt_loss_eps,
        halt_bce_weight=args.halt_bce_weight,
        continue_weight=args.continue_weight,
        prompt_halt_weight=args.prompt_halt_weight,
        deep_loop_prob=args.deep_loop_prob,
        prose_fraction=args.prose_fraction,
        hard_neg_fraction=args.hard_neg_fraction,
        synthetic_facts=args.synthetic_facts,
        synthetic_abstentions=args.synthetic_abstentions,
        starter_chat_items=args.starter_chat_items,
        reasoning_items=args.reasoning_items,
        reasoning_deep_fraction=args.reasoning_deep_fraction,
        abstention_answer=args.abstention_answer,
        retrieval_gate=args.retrieval_gate,
        seed=args.seed,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        loop_count=args.loop_count,
        fp16=args.fp16,
        bf16=args.bf16,
        grad_checkpoint=args.grad_checkpoint,
        log_every=args.log_every,
        eval_rag_stress=args.eval_rag_stress,
        rag_eval_limit=args.rag_eval_limit,
        n_matched_eval=args.n_matched_eval,
        n_paraphrase_eval=args.n_paraphrase_eval,
        n_abstention_eval=args.n_abstention_eval,
        rag_seed=args.rag_seed,
        eval_reasoning=args.eval_reasoning,
        n_reasoning_eval=args.n_reasoning_eval,
        reasoning_seed=args.reasoning_seed,
    )
    print(f"Wrote {summary['outputs']['ckpt_sft']}")
    print(
        f"SFT summary sha256={summary['config_hash'][:12]} wall={summary['wall_time_sec']}s vram={summary['peak_cuda_alloc_gib']}GiB"
    )


if __name__ == "__main__":
    main()
