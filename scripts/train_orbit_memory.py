#!/usr/bin/env python3
"""Phase 2 (Stage 3 / Issue #132): Orbit-Memory 3-arm pilot trainer and evaluator.

Trains and evaluates one matched arm on combined prose + synthetic factual QA:
  - O2: looped sandwich core, no memory
  - B1_retrieval: param-matched plain blocks, always-on memory read, no loops
  - Orbit_Memory: O2 + learned memory gate + ACT early-exit gate

Measures general held-out prose loss, seen vs unseen synthetic factual QA
accuracy & target loss, actual executed loops, memory read rate, and effective
FLOPs/token. Keeps locked splits completely untouched (`assert_not_locked_path`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.knowledge_store import Chunk  # noqa: E402
from kestrel.orbit_core import OrbitConfig  # noqa: E402
from kestrel.orbit_memory import (  # noqa: E402
    VARIANTS,
    FastMemoryIndex,
    SyntheticFact,
    build_orbit_memory_model,
    build_synthetic_fact_dataset,
    effective_eval_flops_per_token,
    fact_answer_match,
    load_corpus_texts,
    math_is_finite,
    variant_memory_accounting,
)
from kestrel.orbit_probes import assert_not_locked_path, encode_probe_pair  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_orbit_pilot import encode_with_tokenizer, resolve_d_ff  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _build_memory_bank(
    *,
    store_dir: Path,
    train_texts: list[str],
    facts: list[SyntheticFact],
    tokenizer: Any,
    mem_len: int,
    max_corpus_chunks: int = 1500,
) -> FastMemoryIndex:
    chunks: list[Chunk] = []
    token_ids: list[list[int]] = []
    for fact in facts:
        chunks.append(
            Chunk(chunk_id=fact.fact_id, text=fact.fact_text, source=fact.split)
        )
        token_ids.append([int(i) for i in tokenizer.encode(fact.fact_text).ids])
    for idx, text in enumerate(train_texts[:max_corpus_chunks]):
        snippet = " ".join(text.split()[:40])
        if not snippet:
            continue
        chunks.append(
            Chunk(chunk_id=f"corpus_{idx:05d}", text=snippet, source="corpus")
        )
        token_ids.append([int(i) for i in tokenizer.encode(snippet).ids])
    return FastMemoryIndex(
        store_dir=store_dir,
        chunks=chunks,
        chunk_token_ids=token_ids,
        mem_len=mem_len,
    )


def _encode_fact_example(
    fact: SyntheticFact, tokenizer: Any, seq_len: int, rng: random.Random
) -> tuple[list[int], list[int], str]:
    """Build one padded (xs, ys, query_text) sample from a seen training fact."""
    if rng.random() < 0.5:
        text = f"{fact.fact_text}\n{fact.question} {fact.answer}"
    else:
        text = f"{fact.question} {fact.answer}"
    ids = [int(i) for i in tokenizer.encode(text).ids][: seq_len + 1]
    if len(ids) < 2:
        raise ValueError(f"Encoded fact too short: {fact.fact_id}")
    xs = ids[:-1]
    ys = ids[1:]
    if len(xs) < seq_len:
        pad_count = seq_len - len(xs)
        xs = xs + [0] * pad_count
        ys = ys + [-100] * pad_count
    # Query strictly with the question prefix so the answer is never leaked in lookup.
    return xs, ys, fact.question


def _sample_mixed_batch(
    *,
    corpus_tokens: list[int],
    seen_facts: list[SyntheticFact],
    tokenizer: Any,
    mem_index: FastMemoryIndex,
    batch_size: int,
    seq_len: int,
    fact_fraction: float,
    rng: random.Random,
    device: str,
) -> tuple[Any, Any, Any]:
    import torch

    xs_list: list[list[int]] = []
    ys_list: list[list[int]] = []
    queries: list[str] = []

    for _ in range(batch_size):
        if seen_facts and rng.random() < fact_fraction:
            fact = rng.choice(seen_facts)
            x_seq, y_seq, query = _encode_fact_example(fact, tokenizer, seq_len, rng)
            xs_list.append(x_seq)
            ys_list.append(y_seq)
            queries.append(query)
        else:
            start = rng.randrange(0, len(corpus_tokens) - seq_len - 1)
            xs_list.append(corpus_tokens[start : start + seq_len])
            ys_list.append(corpus_tokens[start + 1 : start + seq_len + 1])
            prefix_start = max(0, start - 96)
            prefix_ids = corpus_tokens[prefix_start:start]
            queries.append(tokenizer.decode(prefix_ids) if prefix_ids else "context")

    mem_ids = mem_index.lookup_token_ids(queries)
    return (
        torch.tensor(xs_list, dtype=torch.long, device=device),
        torch.tensor(ys_list, dtype=torch.long, device=device),
        torch.tensor(mem_ids, dtype=torch.long, device=device),
    )


def _eval_prose_heldout(
    *,
    model: Any,
    cfg: OrbitConfig,
    variant: str,
    held_tokens: list[int],
    tokenizer: Any,
    mem_index: FastMemoryIndex,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    autocast_ctx: Any,
    device: str,
    seed: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    model.eval()
    losses: list[float] = []
    loops_list: list[float] = []
    mem_rates: list[float] = []
    with torch.inference_mode(), autocast_ctx():
        for _ in range(n_batches):
            xs, ys, mem_t = _sample_mixed_batch(
                corpus_tokens=held_tokens,
                seen_facts=[],
                tokenizer=tokenizer,
                mem_index=mem_index,
                batch_size=batch_size,
                seq_len=seq_len,
                fact_fraction=0.0,
                rng=rng,
                device=device,
            )
            logits, stats = model(xs, mem_idx=mem_t)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab), ys.reshape(-1))
            losses.append(float(loss.item()))
            loops_list.append(float(stats["eval_executed_loops"]))
            mem_rates.append(float(stats["eval_mem_rate"]))
    mean_loss = round(sum(losses) / len(losses), 4)
    mean_loops = round(sum(loops_list) / len(loops_list), 4)
    mean_mem = round(sum(mem_rates) / len(mem_rates), 4)
    return {
        "batches": len(losses),
        "tokens": len(losses) * batch_size * seq_len,
        "loss": mean_loss,
        "mean_executed_loops": mean_loops,
        "mem_read_rate": mean_mem,
        "effective_flops_per_token": effective_eval_flops_per_token(
            cfg, variant, executed_loops=mean_loops, mem_rate=mean_mem
        ),
    }


def _eval_factual_qa(
    *,
    model: Any,
    cfg: OrbitConfig,
    variant: str,
    facts: list[SyntheticFact],
    tokenizer: Any,
    mem_index: FastMemoryIndex,
    autocast_ctx: Any,
    device: str,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    def encode_fn(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text).ids]

    model.eval()
    correct = 0
    nll_sum = 0.0
    target_tok_total = 0
    loops_list: list[float] = []
    mem_rates: list[float] = []

    with torch.inference_mode(), autocast_ctx():
        for fact in facts:
            prompt_ids, target_ids = encode_probe_pair(
                fact.question, fact.answer, encode_fn, max_seq=cfg.max_seq
            )
            mem_ids = mem_index.lookup_token_ids([fact.question])[0]
            mem_t = torch.tensor([mem_ids], dtype=torch.long, device=device)
            full_ids = prompt_ids + target_ids
            full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits, stats = model(full_t, mem_idx=mem_t)
            start = len(prompt_ids) - 1
            end = len(full_ids) - 1
            target_logits = logits[0, start:end].float()
            target_t = torch.tensor(target_ids, dtype=torch.long, device=device)
            nll_sum += float(
                F.cross_entropy(target_logits, target_t, reduction="sum").item()
            )
            target_tok_total += len(target_ids)
            loops_list.append(float(stats["eval_executed_loops"]))
            mem_rates.append(float(stats["eval_mem_rate"]))

            gen_ids: list[int] = []
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            steps_left = min(max_new_tokens, cfg.max_seq - len(prompt_ids))
            for _ in range(steps_left):
                step_logits, _ = model(cur, mem_idx=mem_t)
                next_tok = int(torch.argmax(step_logits[0, -1]).item())
                gen_ids.append(next_tok)
                cur = torch.cat(
                    [cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)],
                    dim=1,
                )
                if "\n" in tokenizer.decode(gen_ids):
                    break
            pred = tokenizer.decode(gen_ids)
            if fact_answer_match(pred, fact.answer):
                correct += 1

    mean_loops = round(sum(loops_list) / max(len(loops_list), 1), 4)
    mean_mem = round(sum(mem_rates) / max(len(mem_rates), 1), 4)
    return {
        "items": len(facts),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(len(facts), 1), 2),
        "target_tokens": target_tok_total,
        "mean_target_loss": round(nll_sum / max(target_tok_total, 1), 4),
        "mean_executed_loops": mean_loops,
        "mem_read_rate": mean_mem,
        "effective_flops_per_token": effective_eval_flops_per_token(
            cfg, variant, executed_loops=mean_loops, mem_rate=mean_mem
        ),
    }


def run_orbit_memory_experiment(
    *,
    variant: str,
    train_corpus: Path,
    heldout_corpus: Path,
    bpe_tokenizer: Path,
    out_dir: Path,
    steps: int = 25000,
    batch_size: int = 8,
    seq_len: int = 256,
    mem_len: int = 24,
    d_model: int = 512,
    d_ff: int | None = None,
    n_heads: int = 8,
    n_layers: int = 12,
    loop_count: int = 4,
    learning_rate: float = 3e-4,
    seed: int = 20260102,
    fact_fraction: float = 0.20,
    n_seen_facts: int = 800,
    n_unseen_facts: int = 200,
    eval_seen_limit: int = 200,
    lambda_loop: float = 0.003,
    lambda_mem: float = 0.002,
    gate_warmup_steps: int | None = None,
    bf16: bool = False,
    fp16: bool = False,
    log_every: int = 500,
    ckpt_every: int = 5000,
    eval_batches: int = 40,
) -> dict[str, Any]:
    """Train and evaluate one Phase 2 Orbit-Memory arm."""
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    for path in (train_corpus, heldout_corpus, bpe_tokenizer, out_dir):
        assert_not_locked_path(path)

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected {VARIANTS}")
    if bf16 and fp16:
        raise ValueError("Specify at most one of bf16 or fp16")

    torch.manual_seed(seed)
    random.seed(seed)
    rng = random.Random(seed)

    bpe = Tokenizer.from_file(str(bpe_tokenizer))
    vocab_size = int(bpe.get_vocab_size())
    train_texts = load_corpus_texts(train_corpus)
    held_texts = load_corpus_texts(heldout_corpus)
    train_tokens = encode_with_tokenizer("\n".join(train_texts), bpe)
    held_tokens = encode_with_tokenizer("\n".join(held_texts), bpe)
    if len(train_tokens) < seq_len * 2 or len(held_tokens) < seq_len * 2:
        raise RuntimeError(
            f"Corpus too small: train={len(train_tokens)}, heldout={len(held_tokens)}"
        )

    seen_facts, unseen_facts = build_synthetic_fact_dataset(
        seed=seed + 100, n_seen=n_seen_facts, n_unseen=n_unseen_facts
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_index = _build_memory_bank(
        store_dir=out_dir / "knowledge_store",
        train_texts=train_texts,
        facts=seen_facts + unseen_facts,
        tokenizer=bpe,
        mem_len=mem_len,
    )

    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=d_model,
        d_ff=resolve_d_ff(d_model, d_ff),
        n_layers_total=n_layers,
        n_heads=n_heads,
        max_seq=seq_len,
        loop_count=loop_count,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = build_orbit_memory_model(cfg, variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    use_fp16 = bool(fp16 and device == "cuda")
    use_bf16 = bool(bf16 and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def autocast_ctx() -> Any:
        if use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_fp16:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    warmup_steps = (
        max(1, steps // 10) if gate_warmup_steps is None else gate_warmup_steps
    )
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        xs, ys, mem_t = _sample_mixed_batch(
            corpus_tokens=train_tokens,
            seen_facts=seen_facts,
            tokenizer=bpe,
            mem_index=mem_index,
            batch_size=batch_size,
            seq_len=seq_len,
            fact_fraction=fact_fraction,
            rng=rng,
            device=device,
        )
        if step <= warmup_steps:
            reg_scale = 0.0
        elif step <= 2 * warmup_steps:
            reg_scale = (step - warmup_steps) / float(max(warmup_steps, 1))
        else:
            reg_scale = 1.0
        with autocast_ctx():
            logits, stats = model(xs, mem_idx=mem_t)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, cfg.vocab), ys.reshape(-1), ignore_index=-100
            )
            loss = (
                ce_loss
                + (lambda_loop * reg_scale) * stats["loop_reg"]
                + (lambda_mem * reg_scale) * stats["mem_reg"]
            )
        if not math_is_finite(float(loss.item())):
            raise RuntimeError(f"{variant} diverged at step {step}: loss={loss.item()}")
        opt.zero_grad()
        if use_fp16:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        if step == 1 or step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "train_ce": round(float(ce_loss.item()), 4),
                "train_mean_loops": round(float(stats["mean_loops"].item()), 4),
                "train_mem_gate": round(float(stats["mean_mem_gate"].item()), 4),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            history.append(row)
            print(row, flush=True)

        if ckpt_every > 0 and (step % ckpt_every == 0 or step == steps):
            ckpt_path = out_dir / (
                "ckpt_final.pt" if step == steps else "ckpt_latest.pt"
            )
            torch.save({"step": step, "model": model.state_dict()}, ckpt_path)

    train_wall_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if device == "cuda"
        else 0.0
    )

    prose_eval = _eval_prose_heldout(
        model=model,
        cfg=cfg,
        variant=variant,
        held_tokens=held_tokens,
        tokenizer=bpe,
        mem_index=mem_index,
        batch_size=batch_size,
        seq_len=seq_len,
        n_batches=eval_batches,
        autocast_ctx=autocast_ctx,
        device=device,
        seed=seed + 999,
    )
    seen_eval_facts = seen_facts[: min(eval_seen_limit, len(seen_facts))]
    seen_qa = _eval_factual_qa(
        model=model,
        cfg=cfg,
        variant=variant,
        facts=seen_eval_facts,
        tokenizer=bpe,
        mem_index=mem_index,
        autocast_ctx=autocast_ctx,
        device=device,
    )
    unseen_qa = _eval_factual_qa(
        model=model,
        cfg=cfg,
        variant=variant,
        facts=unseen_facts,
        tokenizer=bpe,
        mem_index=mem_index,
        autocast_ctx=autocast_ctx,
        device=device,
    )

    tokens_seen = steps * batch_size * seq_len
    result = {
        "step": "orbit_phase2_memory_pilot",
        "git_commit": _git_rev(REPO_ROOT),
        "variant": variant,
        "device": device,
        "device_name": device_name,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "train_wall_sec": train_wall_sec,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": round(tokens_seen / max(train_wall_sec, 1e-6), 1),
        "peak_cuda_alloc_gib": peak_vram_gib,
        "inputs": {
            "train_corpus": str(train_corpus),
            "train_corpus_sha256": _sha256_file(train_corpus),
            "heldout_corpus": str(heldout_corpus),
            "heldout_corpus_sha256": _sha256_file(heldout_corpus),
            "tokenizer": str(bpe_tokenizer),
            "tokenizer_sha256": _sha256_file(bpe_tokenizer),
            "corpus_train_tokens": len(train_tokens),
            "corpus_heldout_tokens": len(held_tokens),
            "store_disk_bytes": mem_index.store.disk_bytes,
            "store_chunks": len(mem_index.chunks),
        },
        "config": {
            "vocab": vocab_size,
            "d_model": d_model,
            "d_ff": cfg.d_ff,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "loop_count": loop_count,
            "steps": steps,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "mem_len": mem_len,
            "learning_rate": learning_rate,
            "seed": seed,
            "fact_fraction": fact_fraction,
            "n_seen_facts": n_seen_facts,
            "n_unseen_facts": n_unseen_facts,
            "lambda_loop": lambda_loop,
            "lambda_mem": lambda_mem,
            "gate_warmup_steps": warmup_steps,
        },
        "accounting": variant_memory_accounting(cfg, variant),
        "history": history,
        "eval": {
            "prose_heldout": prose_eval,
            "seen_facts_qa": seen_qa,
            "unseen_facts_qa": unseen_qa,
        },
        "note": (
            "Orbit-Memory Phase 2 pilot on Suite v3 train/heldout + synthetic facts; "
            "locked.jsonl untouched."
        ),
    }
    out_json = out_dir / f"{variant}.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--train-corpus", type=Path, required=True)
    parser.add_argument("--heldout-corpus", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--mem-len", type=int, default=24)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--loop-count", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--fact-fraction", type=float, default=0.20)
    parser.add_argument("--n-seen-facts", type=int, default=800)
    parser.add_argument("--n-unseen-facts", type=int, default=200)
    parser.add_argument("--eval-seen-limit", type=int, default=200)
    parser.add_argument("--lambda-loop", type=float, default=0.003)
    parser.add_argument("--lambda-mem", type=float, default=0.002)
    parser.add_argument("--gate-warmup-steps", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--eval-batches", type=int, default=40)
    args = parser.parse_args()

    out_dir = args.out_dir or (_private_dir() / "orbit_memory" / args.variant)
    run_orbit_memory_experiment(
        variant=args.variant,
        train_corpus=args.train_corpus,
        heldout_corpus=args.heldout_corpus,
        bpe_tokenizer=args.bpe_tokenizer,
        out_dir=out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        mem_len=args.mem_len,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        loop_count=args.loop_count,
        learning_rate=args.learning_rate,
        seed=args.seed,
        fact_fraction=args.fact_fraction,
        n_seen_facts=args.n_seen_facts,
        n_unseen_facts=args.n_unseen_facts,
        eval_seen_limit=args.eval_seen_limit,
        lambda_loop=args.lambda_loop,
        lambda_mem=args.lambda_mem,
        gate_warmup_steps=args.gate_warmup_steps,
        bf16=args.bf16,
        fp16=args.fp16,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        eval_batches=args.eval_batches,
    )


if __name__ == "__main__":
    main()
