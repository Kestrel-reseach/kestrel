#!/usr/bin/env python3
"""Phase 2+3 (Stage 3 / Issue #132): Orbit-Memory trainer with DDP & resume support.

Trains and evaluates one matched arm on combined prose + synthetic factual QA:
  - O2: looped sandwich core, no memory
  - B1_retrieval: param-matched plain blocks, always-on memory read, no loops
  - Orbit_Memory: O2 + learned memory gate + ACT early-exit gate

Supports single-GPU, multi-GPU DDP via ``torchrun`` (e.g. Kaggle 2x T4),
atomic resumable checkpoints (``--resume``), pre-tokenized uint16 ``.bin``
memmap corpora, and optional ``--grad-checkpoint``. Keeps locked splits
completely untouched (``assert_not_locked_path``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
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
    ARCH_MODES,
    HALT_MODES,
    VARIANTS,
    FastMemoryIndex,
    SyntheticFact,
    build_orbit_memory_model,
    build_reasoning_examples,
    build_synthetic_fact_dataset,
    effective_eval_flops_per_token,
    encode_sft_pair,
    fact_answer_match,
    load_corpus_texts,
    load_token_memmap,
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


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    import torch

    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _load_corpus_tokens_and_snippets(
    path: Path, tokenizer: Any, *, max_corpus_chunks: int = 1500
) -> tuple[Any, list[str]]:
    assert_not_locked_path(path)
    if path.suffix.lower() == ".bin":
        tokens = load_token_memmap(path)
        n_toks = len(tokens)
        vocab_size = int(tokenizer.get_vocab_size())
        head_sample = [int(t) for t in tokens[: min(4096, n_toks)]]
        if head_sample and max(head_sample) >= vocab_size:
            raise ValueError(
                f"Token ID {max(head_sample)} in {path} exceeds vocab_size={vocab_size}"
            )
        snippets: list[str] = []
        span = 40
        if n_toks >= span and max_corpus_chunks > 0:
            step = max(span, n_toks // max_corpus_chunks)
            for start in range(0, n_toks - span + 1, step):
                text = tokenizer.decode([int(t) for t in tokens[start : start + span]])
                cleaned = " ".join(text.split())
                if cleaned:
                    snippets.append(cleaned)
                if len(snippets) >= max_corpus_chunks:
                    break
        return tokens, snippets

    texts = load_corpus_texts(path)
    tokens = encode_with_tokenizer("\n".join(texts), tokenizer)
    snippets = []
    for text in texts[:max_corpus_chunks]:
        snippet = " ".join(text.split()[:40])
        if snippet:
            snippets.append(snippet)
    return tokens, snippets


def _build_memory_bank(
    *,
    store_dir: Path,
    corpus_snippets: list[str],
    facts: list[SyntheticFact],
    tokenizer: Any,
    mem_len: int,
    build_store: bool = True,
) -> FastMemoryIndex:
    chunks: list[Chunk] = []
    token_ids: list[list[int]] = []
    for fact in facts:
        chunks.append(
            Chunk(chunk_id=fact.fact_id, text=fact.fact_text, source=fact.split)
        )
        token_ids.append([int(i) for i in tokenizer.encode(fact.fact_text).ids])
    for idx, snippet in enumerate(corpus_snippets):
        chunks.append(
            Chunk(chunk_id=f"corpus_{idx:05d}", text=snippet, source="corpus")
        )
        token_ids.append([int(i) for i in tokenizer.encode(snippet).ids])
    return FastMemoryIndex(
        store_dir=store_dir,
        chunks=chunks,
        chunk_token_ids=token_ids,
        mem_len=mem_len,
        build_store=build_store,
    )


def _encode_fact_example(
    fact: SyntheticFact, tokenizer: Any, seq_len: int
) -> tuple[list[int], list[int], str]:
    """Build one padded (xs, ys, query_text) QA sample ending with newline stop."""
    text = f"{fact.question} {fact.answer}\n"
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
    corpus_tokens: Any,
    seen_facts: list[SyntheticFact],
    tokenizer: Any,
    mem_index: FastMemoryIndex,
    batch_size: int,
    seq_len: int,
    fact_fraction: float,
    rng: random.Random,
    device: str,
    reasoning_pool: list[tuple[list[int], list[int]]] | None = None,
    reasoning_fraction: float = 0.0,
) -> tuple[Any, Any, Any]:
    import torch

    n_corpus = len(corpus_tokens)
    xs_list: list[list[int]] = []
    ys_list: list[list[int]] = []
    queries: list[str] = []
    neutral_indices: list[int] = []

    for batch_i in range(batch_size):
        roll = rng.random()
        if seen_facts and roll < fact_fraction:
            fact = rng.choice(seen_facts)
            x_seq, y_seq, query = _encode_fact_example(fact, tokenizer, seq_len)
            xs_list.append(x_seq)
            ys_list.append(y_seq)
            queries.append(query)
        elif reasoning_pool and roll < (fact_fraction + reasoning_fraction):
            x_seq, y_seq = rng.choice(reasoning_pool)
            xs_list.append(x_seq)
            ys_list.append(y_seq)
            queries.append("context")
            neutral_indices.append(batch_i)
        else:
            start = rng.randrange(0, n_corpus - seq_len - 1)
            xs_list.append([int(t) for t in corpus_tokens[start : start + seq_len]])
            ys_list.append(
                [int(t) for t in corpus_tokens[start + 1 : start + seq_len + 1]]
            )
            prefix_start = max(0, start - 96)
            prefix_ids = [int(t) for t in corpus_tokens[prefix_start:start]]
            queries.append(tokenizer.decode(prefix_ids) if prefix_ids else "context")

    mem_ids = mem_index.lookup_token_ids(queries)
    if neutral_indices:
        pad_slot = [0] * mem_index.mem_len
        for batch_i in neutral_indices:
            mem_ids[batch_i] = pad_slot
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
    held_tokens: Any,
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
            cfg,
            variant,
            executed_loops=mean_loops,
            mem_rate=mean_mem,
            arch=getattr(model, "arch", "legacy"),
            n_kv_heads=getattr(model, "n_kv_heads", None),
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
            cfg,
            variant,
            executed_loops=mean_loops,
            mem_rate=mean_mem,
            arch=getattr(model, "arch", "legacy"),
            n_kv_heads=getattr(model, "n_kv_heads", None),
        ),
    }


def _validate_resume_checkpoint(
    ckpt: Any,
    resume_path: Path,
    *,
    variant: str,
    cfg: OrbitConfig,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> None:
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Invalid checkpoint structure in {resume_path}")
    saved_cfg = ckpt.get("config")
    if saved_cfg is not None:
        eff_kv = cfg.n_heads if n_kv_heads is None else int(n_kv_heads)
        expected = {
            "variant": variant,
            "vocab": cfg.vocab,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "n_layers": cfg.n_layers_total,
            "loop_count": cfg.loop_count,
            "seq_len": cfg.max_seq,
        }
        for key, exp_val in expected.items():
            if saved_cfg.get(key) != exp_val:
                raise ValueError(
                    f"Resume checkpoint {resume_path} mismatch on {key}: "
                    f"ckpt={saved_cfg.get(key)!r} vs cli={exp_val!r}"
                )
        ckpt_arch = str(saved_cfg.get("arch") or "legacy")
        if ckpt_arch != arch:
            raise ValueError(
                f"Resume checkpoint {resume_path} mismatch on arch: "
                f"ckpt={ckpt_arch!r} vs cli={arch!r}"
            )
        ckpt_kv = int(saved_cfg.get("n_kv_heads", cfg.n_heads))
        if ckpt_kv != eff_kv:
            raise ValueError(
                f"Resume checkpoint {resume_path} mismatch on n_kv_heads: "
                f"ckpt={ckpt_kv!r} vs cli={eff_kv!r}"
            )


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
    fact_fraction: float = 0.25,
    reasoning_fraction: float = 0.0,
    n_reasoning_train: int = 4000,
    reasoning_deep_fraction: float = 0.5,
    n_seen_facts: int = 4000,
    n_unseen_facts: int = 200,
    eval_seen_limit: int = 200,
    lambda_loop: float = 0.003,
    lambda_mem: float = 0.0008,
    halt_mode: str = "linear",
    halt_loss_eps: float = 0.02,
    halt_bce_weight: float = 0.5,
    continue_weight: float = 1.0,
    prompt_halt_weight: float = 0.0,
    deep_loop_prob: float = 0.5,
    gate_warmup_steps: int | None = None,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
    rope_theta: float = 10000.0,
    bf16: bool = False,
    fp16: bool = False,
    grad_checkpoint: bool = False,
    resume: Path | None = None,
    log_every: int = 500,
    ckpt_every: int = 5000,
    eval_batches: int = 40,
) -> dict[str, Any]:
    """Train and evaluate one Phase 2/3 Orbit-Memory arm (single-GPU or torchrun DDP)."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from tokenizers import Tokenizer

    paths_to_check = [train_corpus, heldout_corpus, bpe_tokenizer, out_dir]
    if resume is not None:
        paths_to_check.append(resume)
    for path in paths_to_check:
        assert_not_locked_path(path)

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected {VARIANTS}")
    if halt_mode not in HALT_MODES:
        raise ValueError(f"Unknown halt_mode {halt_mode!r}; expected {HALT_MODES}")
    if arch not in ARCH_MODES:
        raise ValueError(f"Unknown arch {arch!r}; expected {ARCH_MODES}")
    eff_n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
    if eff_n_kv_heads < 1 or n_heads % eff_n_kv_heads != 0:
        raise ValueError(
            f"n_kv_heads must divide n_heads={n_heads} and be >= 1, got {eff_n_kv_heads}"
        )
    if arch == "legacy" and eff_n_kv_heads != n_heads:
        raise ValueError(
            f"n_kv_heads={eff_n_kv_heads} requires --arch modern (got legacy)"
        )
    if rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be > 0, got {rope_theta}")
    if not (0.0 <= fact_fraction <= 1.0):
        raise ValueError(f"fact_fraction must be in [0, 1], got {fact_fraction}")
    if not (0.0 <= reasoning_fraction <= 1.0):
        raise ValueError(
            f"reasoning_fraction must be in [0, 1], got {reasoning_fraction}"
        )
    if fact_fraction + reasoning_fraction > 1.0:
        raise ValueError(
            "fact_fraction + reasoning_fraction must be <= 1.0, "
            f"got {fact_fraction} + {reasoning_fraction}"
        )
    if n_reasoning_train < 0:
        raise ValueError(f"n_reasoning_train must be >= 0, got {n_reasoning_train}")
    if reasoning_fraction > 0.0 and n_reasoning_train == 0:
        raise ValueError("n_reasoning_train must be > 0 when reasoning_fraction > 0")
    if not (0.0 <= reasoning_deep_fraction <= 1.0):
        raise ValueError(
            f"reasoning_deep_fraction must be in [0, 1], got {reasoning_deep_fraction}"
        )
    if prompt_halt_weight < 0.0:
        raise ValueError(f"prompt_halt_weight must be >= 0, got {prompt_halt_weight}")
    if bf16 and fp16:
        raise ValueError("Specify at most one of bf16 or fp16")
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    is_main = rank == 0

    has_cuda = torch.cuda.is_available()
    if is_distributed and has_cuda and torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"DDP world_size={world_size} exceeds CUDA device_count={torch.cuda.device_count()}"
        )
    ddp_initialized = False
    if is_distributed:
        backend = "nccl" if has_cuda else "gloo"
        dist.init_process_group(backend=backend)
        ddp_initialized = True

    try:
        if has_cuda:
            if is_distributed:
                torch.cuda.set_device(local_rank)
                device = f"cuda:{local_rank}"
            else:
                device = "cuda"
            device_name = torch.cuda.get_device_name(
                local_rank if is_distributed else 0
            )
            torch.cuda.reset_peak_memory_stats()
        else:
            device = "cpu"
            device_name = "cpu"

        torch.manual_seed(seed + rank)
        random.seed(seed + rank)
        rng = random.Random(seed + rank)

        bpe = Tokenizer.from_file(str(bpe_tokenizer))
        vocab_size = int(bpe.get_vocab_size())
        train_tokens, train_snippets = _load_corpus_tokens_and_snippets(
            train_corpus, bpe
        )
        held_tokens, _ = _load_corpus_tokens_and_snippets(
            heldout_corpus, bpe, max_corpus_chunks=0
        )
        if len(train_tokens) < seq_len * 2 or len(held_tokens) < seq_len * 2:
            raise RuntimeError(
                f"Corpus too small: train={len(train_tokens)}, heldout={len(held_tokens)}"
            )

        seen_facts, unseen_facts = build_synthetic_fact_dataset(
            seed=seed + 100, n_seen=n_seen_facts, n_unseen=n_unseen_facts
        )
        reasoning_pool: list[tuple[list[int], list[int]]] = []
        if reasoning_fraction > 0.0:
            raw_reasoning = build_reasoning_examples(
                seed=seed + 200,
                count=n_reasoning_train,
                deep_fraction=reasoning_deep_fraction,
            )

            def _enc_reasoning(text: str) -> list[int]:
                return [int(i) for i in bpe.encode(text).ids]

            for ex in raw_reasoning:
                reasoning_pool.append(
                    encode_sft_pair(
                        ex["prompt"], ex["response"], _enc_reasoning, max_seq=seq_len
                    )
                )
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        mem_index = _build_memory_bank(
            store_dir=out_dir / "knowledge_store",
            corpus_snippets=train_snippets,
            facts=seen_facts + unseen_facts,
            tokenizer=bpe,
            mem_len=mem_len,
            build_store=is_main,
        )
        if is_distributed:
            dist.barrier()

        cfg = OrbitConfig(
            vocab=vocab_size,
            d_model=d_model,
            d_ff=resolve_d_ff(d_model, d_ff),
            n_layers_total=n_layers,
            n_heads=n_heads,
            max_seq=seq_len,
            loop_count=loop_count,
        )
        raw_model = build_orbit_memory_model(
            cfg,
            variant,
            use_checkpoint=grad_checkpoint,
            halt_mode=halt_mode,
            halt_loss_eps=halt_loss_eps,
            continue_weight=continue_weight,
            prompt_halt_weight=prompt_halt_weight,
            deep_loop_prob=deep_loop_prob,
            arch=arch,
            n_kv_heads=eff_n_kv_heads,
            rope_theta=rope_theta,
        ).to(device)
        opt = torch.optim.AdamW(raw_model.parameters(), lr=learning_rate)
        use_fp16 = bool(fp16 and has_cuda)
        use_bf16 = bool(bf16 and has_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        start_step = 1
        elapsed_prev_sec = 0.0
        tokens_seen_total = 0
        history: list[dict[str, Any]] = []
        if resume is not None:
            ckpt = torch.load(resume, map_location="cpu", weights_only=False)
            _validate_resume_checkpoint(
                ckpt,
                resume,
                variant=variant,
                cfg=cfg,
                arch=arch,
                n_kv_heads=eff_n_kv_heads,
            )
            raw_model.load_state_dict(ckpt["model"], strict=True)
            if ckpt.get("optimizer") is not None:
                opt.load_state_dict(ckpt["optimizer"])
            if use_fp16 and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            if is_main and ckpt.get("rng_state") is not None:
                rng.setstate(ckpt["rng_state"])
            if isinstance(ckpt.get("history"), list):
                history = list(ckpt["history"])
            elapsed_prev_sec = float(ckpt.get("elapsed_prev_sec", 0.0))
            tokens_seen_total = int(ckpt.get("tokens_seen_total", 0))
            start_step = int(ckpt["step"]) + 1

        model: Any = (
            DDP(raw_model, device_ids=[local_rank] if has_cuda else None)
            if is_distributed
            else raw_model
        )

        def autocast_ctx() -> Any:
            if use_bf16:
                return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_fp16:
                return torch.autocast(device_type="cuda", dtype=torch.float16)
            return contextlib.nullcontext()

        warmup_steps = (
            max(1, steps // 10) if gate_warmup_steps is None else gate_warmup_steps
        )
        t0 = time.perf_counter()
        model.train()
        for step in range(start_step, steps + 1):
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
                reasoning_pool=reasoning_pool,
                reasoning_fraction=reasoning_fraction,
            )
            if step <= warmup_steps:
                reg_scale = 0.0
            elif step <= 2 * warmup_steps:
                reg_scale = (step - warmup_steps) / float(max(warmup_steps, 1))
            else:
                reg_scale = 1.0
            with autocast_ctx():
                logits, stats = model(xs, mem_idx=mem_t, targets=ys)
                ce_loss = F.cross_entropy(
                    logits.reshape(-1, cfg.vocab), ys.reshape(-1), ignore_index=-100
                )
                loss = ce_loss + (lambda_mem * reg_scale) * stats["mem_reg"]
                if halt_mode == "loss_gated":
                    loss = loss + halt_bce_weight * stats["halt_loss"]
                elif halt_mode == "linear":
                    loss = loss + (lambda_loop * reg_scale) * stats["loop_reg"]
            if not math_is_finite(float(loss.item())):
                raise RuntimeError(
                    f"{variant} rank={rank} diverged at step {step}: loss={loss.item()}"
                )
            opt.zero_grad()
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tokens_seen_total += batch_size * seq_len * world_size

            if is_main and (step == 1 or step % log_every == 0 or step == steps):
                row = {
                    "step": step,
                    "train_ce": round(float(ce_loss.item()), 4),
                    "train_mean_loops": round(float(stats["mean_loops"].item()), 4),
                    "train_mem_gate": round(float(stats["mean_mem_gate"].item()), 4),
                    "elapsed_sec": round(
                        elapsed_prev_sec + (time.perf_counter() - t0), 2
                    ),
                }
                if halt_mode == "loss_gated":
                    row["train_halt_loss"] = round(float(stats["halt_loss"].item()), 4)
                    row["train_step_drop"] = round(
                        float(stats["mean_step_loss_drop"].item()), 4
                    )
                    row["train_cont_rate"] = round(
                        float(stats["halt_continue_rate"].item()), 4
                    )
                history.append(row)
                print(row, flush=True)

            if is_main and ckpt_every > 0 and (step % ckpt_every == 0 or step == steps):
                ckpt_path = out_dir / (
                    "ckpt_final.pt" if step == steps else "ckpt_latest.pt"
                )
                _atomic_torch_save(
                    {
                        "step": step,
                        "tokens_seen_total": tokens_seen_total,
                        "model": raw_model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict() if use_fp16 else None,
                        "rng_state": rng.getstate(),
                        "history": history,
                        "elapsed_prev_sec": round(
                            elapsed_prev_sec + (time.perf_counter() - t0), 2
                        ),
                        "config": {
                            "variant": variant,
                            "vocab": vocab_size,
                            "d_model": d_model,
                            "d_ff": cfg.d_ff,
                            "n_layers": n_layers,
                            "n_heads": n_heads,
                            "loop_count": loop_count,
                            "seq_len": seq_len,
                            "halt_mode": halt_mode,
                            "halt_norm": bool(raw_model.halt_norm),
                            "arch": arch,
                            "n_kv_heads": eff_n_kv_heads,
                            "rope_theta": rope_theta,
                        },
                    },
                    ckpt_path,
                )

        if is_distributed:
            dist.barrier()

        session_wall_sec = round(time.perf_counter() - t0, 2)
        total_wall_sec = round(elapsed_prev_sec + session_wall_sec, 2)
        peak_vram_gib = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3) if has_cuda else 0.0
        )

        if not is_main:
            return {"variant": variant, "rank": rank, "world_size": world_size}

        prose_eval = _eval_prose_heldout(
            model=raw_model,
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
            model=raw_model,
            cfg=cfg,
            variant=variant,
            facts=seen_eval_facts,
            tokenizer=bpe,
            mem_index=mem_index,
            autocast_ctx=autocast_ctx,
            device=device,
        )
        unseen_qa = _eval_factual_qa(
            model=raw_model,
            cfg=cfg,
            variant=variant,
            facts=unseen_facts,
            tokenizer=bpe,
            mem_index=mem_index,
            autocast_ctx=autocast_ctx,
            device=device,
        )

        tokens_seen = tokens_seen_total
        result = {
            "step": "orbit_phase2_memory_pilot",
            "git_commit": _git_rev(REPO_ROOT),
            "variant": variant,
            "device": device,
            "device_name": device_name,
            "world_size": world_size,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "grad_checkpoint": bool(grad_checkpoint),
            "resumed_from": str(resume) if resume is not None else None,
            "start_step": start_step,
            "session_wall_sec": session_wall_sec,
            "train_wall_sec": total_wall_sec,
            "tokens_seen": tokens_seen,
            "tokens_per_sec": round(tokens_seen / max(total_wall_sec, 1e-6), 1),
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
                "world_size": world_size,
                "seq_len": seq_len,
                "mem_len": mem_len,
                "learning_rate": learning_rate,
                "seed": seed,
                "fact_fraction": fact_fraction,
                "reasoning_fraction": reasoning_fraction,
                "n_reasoning_train": n_reasoning_train if reasoning_fraction > 0 else 0,
                "reasoning_deep_fraction": reasoning_deep_fraction,
                "n_seen_facts": n_seen_facts,
                "n_unseen_facts": n_unseen_facts,
                "lambda_loop": lambda_loop,
                "lambda_mem": lambda_mem,
                "halt_mode": halt_mode,
                "halt_norm": bool(raw_model.halt_norm),
                "arch": arch,
                "n_kv_heads": eff_n_kv_heads,
                "rope_theta": rope_theta,
                "halt_loss_eps": halt_loss_eps,
                "halt_bce_weight": halt_bce_weight,
                "continue_weight": continue_weight,
                "prompt_halt_weight": prompt_halt_weight,
                "deep_loop_prob": deep_loop_prob,
                "gate_warmup_steps": warmup_steps,
            },
            "accounting": variant_memory_accounting(
                cfg, variant, arch=arch, n_kv_heads=eff_n_kv_heads
            ),
            "history": history,
            "eval": {
                "prose_heldout": prose_eval,
                "seen_facts_qa": seen_qa,
                "unseen_facts_qa": unseen_qa,
            },
            "note": (
                "Orbit-Memory pilot on public/private non-locked train+heldout + synthetic facts; "
                "locked.jsonl untouched."
            ),
        }
        out_json = out_dir / f"{variant}.json"
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_json}", flush=True)
        return result
    finally:
        if ddp_initialized:
            dist.destroy_process_group()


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
    parser.add_argument("--fact-fraction", type=float, default=0.25)
    parser.add_argument("--reasoning-fraction", type=float, default=0.0)
    parser.add_argument("--n-reasoning-train", type=int, default=4000)
    parser.add_argument("--reasoning-deep-fraction", type=float, default=0.5)
    parser.add_argument("--n-seen-facts", type=int, default=4000)
    parser.add_argument("--n-unseen-facts", type=int, default=200)
    parser.add_argument("--eval-seen-limit", type=int, default=200)
    parser.add_argument("--lambda-loop", type=float, default=0.003)
    parser.add_argument("--lambda-mem", type=float, default=0.0008)
    parser.add_argument("--halt-mode", default="linear", choices=HALT_MODES)
    parser.add_argument("--arch", default="legacy", choices=ARCH_MODES)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--halt-loss-eps", type=float, default=0.02)
    parser.add_argument("--halt-bce-weight", type=float, default=0.5)
    parser.add_argument("--continue-weight", type=float, default=1.0)
    parser.add_argument("--prompt-halt-weight", type=float, default=0.0)
    parser.add_argument("--deep-loop-prob", type=float, default=0.5)
    parser.add_argument("--gate-warmup-steps", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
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
        reasoning_fraction=args.reasoning_fraction,
        n_reasoning_train=args.n_reasoning_train,
        reasoning_deep_fraction=args.reasoning_deep_fraction,
        n_seen_facts=args.n_seen_facts,
        n_unseen_facts=args.n_unseen_facts,
        eval_seen_limit=args.eval_seen_limit,
        lambda_loop=args.lambda_loop,
        lambda_mem=args.lambda_mem,
        halt_mode=args.halt_mode,
        arch=args.arch,
        n_kv_heads=args.n_kv_heads,
        rope_theta=args.rope_theta,
        halt_loss_eps=args.halt_loss_eps,
        halt_bce_weight=args.halt_bce_weight,
        continue_weight=args.continue_weight,
        prompt_halt_weight=args.prompt_halt_weight,
        deep_loop_prob=args.deep_loop_prob,
        gate_warmup_steps=args.gate_warmup_steps,
        bf16=args.bf16,
        fp16=args.fp16,
        grad_checkpoint=args.grad_checkpoint,
        resume=args.resume,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        eval_batches=args.eval_batches,
    )


if __name__ == "__main__":
    main()
