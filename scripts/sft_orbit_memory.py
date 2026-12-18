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
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.knowledge_store import Chunk  # noqa: E402
from kestrel.orbit_memory import (  # noqa: E402
    VARIANTS,
    FastMemoryIndex,
    SyntheticFact,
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
) -> list[tuple[list[int], list[int], str]]:
    def encode_fn(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text).ids]

    pool: list[tuple[list[int], list[int], str]] = []
    for ex in examples:
        xs, ys = encode_sft_pair(
            ex["prompt"], ex["response"], encode_fn, max_seq=seq_len
        )
        pool.append((xs, ys, ex["prompt"]))
    if not pool:
        raise ValueError("Encoded SFT pool is empty")
    return pool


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
    lambda_loop: float = 0.003,
    lambda_mem: float = 0.0008,
    prose_fraction: float = 0.0,
    synthetic_facts: int = 400,
    synthetic_abstentions: int = 200,
    abstention_answer: str = "Unknown",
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
    if prose_fraction > 0.0 and corpus_path is None:
        raise ValueError("--corpus is required when --prose-fraction > 0")
    if sft_jsonl is None and synthetic_facts + synthetic_abstentions == 0:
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
            bf16=bf16,
            fp16=fp16,
            limit=rag_eval_limit,
        )

    use_fp16 = bool(fp16 and has_cuda)
    use_bf16 = bool(bf16 and has_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    autocast_ctx = _autocast_ctx(bf16=use_bf16, fp16=use_fp16, device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        xs_list: list[list[int]] = []
        ys_list: list[list[int]] = []
        queries: list[str] = []
        for _ in range(batch_size):
            if corpus_tokens is not None and rng.random() < prose_fraction:
                px, py, pq_t = _sample_mixed_batch(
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
                sx, sy, sq = rng.choice(sft_pool)
                xs_list.append(sx)
                ys_list.append(sy)
                queries.append(sq)

        mem_ids = mem_index.lookup_token_ids(queries)
        xs_t = torch.tensor(xs_list, dtype=torch.long, device=device)
        ys_t = torch.tensor(ys_list, dtype=torch.long, device=device)
        mem_t = torch.tensor(mem_ids, dtype=torch.long, device=device)

        with autocast_ctx:
            logits, stats = model(xs_t, mem_idx=mem_t)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, cfg.vocab), ys_t.reshape(-1), ignore_index=-100
            )
            loss = (
                ce_loss
                + lambda_loop * stats["loop_reg"]
                + lambda_mem * stats["mem_reg"]
            )

        if not math_is_finite(float(loss.item())):
            raise RuntimeError(f"SFT diverged at step {step}: loss={loss.item()}")

        opt.zero_grad()
        if use_fp16:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        if step == 1 or (log_every > 0 and step % log_every == 0) or step == steps:
            row = {
                "step": step,
                "sft_ce": round(float(ce_loss.item()), 4),
                "mean_loops": round(float(stats["mean_loops"].item()), 4),
                "mem_gate": round(float(stats["mean_mem_gate"].item()), 4),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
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
            bf16=bf16,
            fp16=fp16,
            limit=rag_eval_limit,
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
        "train_seq_len": train_seq_len,
        "mem_len": mem_len,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "lambda_loop": lambda_loop,
        "lambda_mem": lambda_mem,
        "prose_fraction": prose_fraction,
        "synthetic_facts": synthetic_facts,
        "synthetic_abstentions": synthetic_abstentions,
        "custom_jsonl_records": len(custom_records),
        "abstention_answer": abstention_answer,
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
    parser.add_argument("--lambda-loop", type=float, default=0.003)
    parser.add_argument("--lambda-mem", type=float, default=0.0008)
    parser.add_argument("--prose-fraction", type=float, default=0.0)
    parser.add_argument("--synthetic-facts", type=int, default=400)
    parser.add_argument("--synthetic-abstentions", type=int, default=200)
    parser.add_argument("--abstention-answer", default="Unknown")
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
        lambda_loop=args.lambda_loop,
        lambda_mem=args.lambda_mem,
        prose_fraction=args.prose_fraction,
        synthetic_facts=args.synthetic_facts,
        synthetic_abstentions=args.synthetic_abstentions,
        abstention_answer=args.abstention_answer,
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
    )
    print(f"Wrote {summary['outputs']['ckpt_sft']}")
    print(
        f"SFT summary sha256={summary['config_hash'][:12]} wall={summary['wall_time_sec']}s vram={summary['peak_cuda_alloc_gib']}GiB"
    )


if __name__ == "__main__":
    main()
