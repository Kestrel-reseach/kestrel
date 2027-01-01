#!/usr/bin/env python3
"""Evaluate pure-LM GPU checkpoints (B1_modern / Orbit_fixed_L*) saved by train_orbit_lm_gpu.py.

Modes:
  - domains: sequential non-wrapping held-out cross-entropy & perplexity per --heldout NAME=PATH
  - reasoning: disjoint synthetic reasoning suite (n=200 default, PR #151 strict extractor)
  - probes: eval-only Suite v3 depth probes (depths 2..12; locked splits rejected)
  - rag_stress: eval-only 3-slice Hard-RAG stress test with BM25 inline-RAG context
  - ask: single-prompt greedy or sampled text generation
  - chat: interactive BM25 inline-RAG terminal chat loop

Examples:
  python scripts/eval_orbit_lm_gpu.py --mode domains \
    --ckpt ckpt_final.pt --bpe-tokenizer tokenizer_32k.json \
    --heldout fineweb_edu=heldout_fineweb_edu.bin --fp16 --out eval_domains.json

  python scripts/eval_orbit_lm_gpu.py --mode reasoning \
    --ckpt ckpt_final.pt --bpe-tokenizer tokenizer_32k.json \
    --fp16 --out eval_reasoning.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.knowledge_store import Chunk  # noqa: E402
from kestrel.orbit_lm_gpu import (  # noqa: E402
    OrbitLMConfig,
    build_modern_lm_model,
    count_expected_params,
    estimate_flops_per_token,
    sha256_file,
)
from kestrel.orbit_memory import (  # noqa: E402
    HardRagItem,
    SyntheticFact,
    build_hard_rag_suite,
    build_reasoning_eval_suite,
    fact_answer_match,
)
from kestrel.orbit_probes import (  # noqa: E402
    aggregate_probe_metrics,
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
)
from scripts.eval_orbit_memory import _prepare_memory_index  # noqa: E402
from scripts.run_phase1_validation import wilson_ci  # noqa: E402
from scripts.train_orbit_memory import (  # noqa: E402
    _build_memory_bank,
    _load_corpus_tokens_and_snippets,
)

LOGGER = logging.getLogger("eval_orbit_lm_gpu")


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


def load_orbit_lm_checkpoint(
    *,
    ckpt_path: Path,
    tokenizer_path: Path,
    fp16: bool = False,
    bf16: bool = False,
    cpu: bool = False,
) -> tuple[Any, Any, OrbitLMConfig, int, int, Any, str]:
    """Load and validate an ``orbit_lm_gpu.py`` checkpoint for inference."""
    import torch
    from tokenizers import Tokenizer

    assert_not_locked_path(ckpt_path)
    assert_not_locked_path(tokenizer_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer: {tokenizer_path}")
    if fp16 and bf16:
        raise ValueError("Specify at most one of --fp16 or --bf16")

    bpe = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(bpe.get_vocab_size())

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Malformed checkpoint payload in {ckpt_path}")

    raw_cfg = ckpt["config"]
    cfg = OrbitLMConfig(**raw_cfg)
    cfg.validate()
    if cfg.vocab != vocab_size:
        raise ValueError(f"Vocab mismatch: ckpt={cfg.vocab} vs tokenizer={vocab_size}")
    if "config_hash" in ckpt and ckpt["config_hash"] != cfg.config_hash:
        raise ValueError(
            f"Checkpoint config_hash mismatch: stored={ckpt['config_hash'][:12]} "
            f"vs computed={cfg.config_hash[:12]}"
        )

    device = (
        torch.device("cpu")
        if (cpu or not torch.cuda.is_available())
        else torch.device("cuda")
    )
    dtype = torch.float32
    if device.type == "cuda":
        if fp16:
            dtype = torch.float16
        elif bf16:
            dtype = torch.bfloat16

    model = build_modern_lm_model(cfg, grad_checkpoint=False)
    model.load_state_dict(ckpt["model"])
    actual_params = sum(p.numel() for p in model.parameters())
    expected_params = count_expected_params(cfg)
    if actual_params != expected_params:
        raise RuntimeError(
            f"Param mismatch: actual={actual_params} vs expected={expected_params}"
        )
    model = model.to(device=device, dtype=dtype).eval()
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    step = int(ckpt.get("step", 0))
    tokens_seen = int(ckpt.get("tokens_seen", 0))
    return model, bpe, cfg, step, tokens_seen, device, device_name


def _greedy_or_sample_generate(
    *,
    model: Any,
    cfg: OrbitLMConfig,
    prompt_ids: list[int],
    device: Any,
    max_new_tokens: int,
    temperature: float = 0.0,
    stop_on_newline: bool = False,
    newline_token_ids: set[int] | None = None,
    stop_on_probe_int: bool = False,
    decode_fn: Any = None,
) -> list[int]:
    import torch

    if not prompt_ids:
        raise ValueError("Prompt token list cannot be empty")
    if len(prompt_ids) >= cfg.max_seq:
        raise ValueError(
            f"Prompt length {len(prompt_ids)} must be < max_seq={cfg.max_seq}"
        )
    ids = list(prompt_ids)
    out: list[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            ctx = ids[-cfg.max_seq :]
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            logits, _ = model(x)
            next_logits = logits[0, -1].float()
            if temperature > 0.0:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                tok = int(torch.argmax(next_logits).item())
            out.append(tok)
            ids.append(tok)
            if stop_on_newline and newline_token_ids and tok in newline_token_ids:
                break
            if stop_on_probe_int and decode_fn is not None and len(out) >= 1:
                text = decode_fn(out)
                if "\n" in text:
                    break
    return out


def _score_target_loss(
    *,
    model: Any,
    cfg: OrbitLMConfig,
    prompt_ids: list[int],
    target_ids: list[int],
    device: Any,
) -> tuple[float, int]:
    import torch
    import torch.nn.functional as F

    full = prompt_ids + target_ids
    if len(full) > cfg.max_seq:
        raise ValueError(
            f"Combined prompt+target length {len(full)} exceeds max_seq={cfg.max_seq}"
        )
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[len(prompt_ids) :]], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits, _ = model(x)
        tgt_logits = logits[:, len(prompt_ids) - 1 :, :]
        nll = F.cross_entropy(
            tgt_logits.float().reshape(-1, cfg.vocab),
            y.reshape(-1),
            reduction="sum",
        )
    return float(nll.item()), len(target_ids)


def eval_domains(
    *,
    model: Any,
    cfg: OrbitLMConfig,
    heldout_specs: list[tuple[str, Path]],
    seq_len: int,
    max_seqs: int,
    device: Any,
) -> dict[str, Any]:
    """Compute exact non-wrapping sequential cross-entropy per held-out domain."""
    import torch
    import torch.nn.functional as F

    if not heldout_specs:
        raise ValueError("--heldout NAME=PATH is required for --mode domains")
    if seq_len < 2 or seq_len > cfg.max_seq:
        raise ValueError(f"seq_len={seq_len} must be in [2, max_seq={cfg.max_seq}]")

    domains: dict[str, Any] = {}
    for name, path in heldout_specs:
        assert_not_locked_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing heldout file: {path}")
        size_bytes = path.stat().st_size
        if size_bytes % 2 != 0:
            raise ValueError(f"Odd byte size in uint16 token file: {path}")
        n_tok_file = size_bytes // 2
        mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tok_file,))
        n_avail = (n_tok_file - 1) // seq_len
        if n_avail < 1:
            raise ValueError(
                f"Heldout file {path} ({n_tok_file} tok) too short for seq_len={seq_len}"
            )
        n_seqs = min(max_seqs, n_avail) if max_seqs > 0 else n_avail
        total_nll = 0.0
        total_tok = 0
        with torch.inference_mode():
            for i in range(n_seqs):
                start = i * seq_len
                arr = np.asarray(mm[start : start + seq_len + 1], dtype=np.int64)
                x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
                logits, _ = model(x)
                nll = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab),
                    y.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_tok += seq_len
        mean_loss = total_nll / max(1, total_tok)
        domains[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "seq_len": seq_len,
            "sequences": n_seqs,
            "tokens": total_tok,
            "loss": round(mean_loss, 4),
            "perplexity": round(math.exp(min(20.0, mean_loss)), 2),
        }
    return domains


def _summarize_correct(
    correct: int, total: int, nll_sum: float, tok_sum: int
) -> dict[str, Any]:
    acc = (100.0 * correct / total) if total > 0 else 0.0
    lo, hi = wilson_ci(correct, total) if total > 0 else (0.0, 0.0)
    return {
        "items": total,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "wilson_ci_95_pct": [round(lo, 2), round(hi, 2)],
        "target_tokens": tok_sum,
        "mean_target_loss": round(nll_sum / max(1, tok_sum), 4),
    }


def eval_reasoning(
    *,
    model: Any,
    bpe: Any,
    cfg: OrbitLMConfig,
    device: Any,
    n_shallow: int,
    n_deep: int,
    reasoning_seed: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    items = build_reasoning_eval_suite(
        seed=reasoning_seed, n_shallow=n_shallow, n_deep=n_deep
    )
    encode_fn = lambda s: list(bpe.encode(s).ids)  # noqa: E731
    decode_fn = lambda ids: bpe.decode(ids)  # noqa: E731

    buckets: dict[str, list[tuple[bool, float, int]]] = defaultdict(list)
    by_task: dict[str, list[tuple[bool, float, int]]] = defaultdict(list)
    non_bare_hits = 0

    for it in items:
        prompt_ids, target_ids = encode_probe_pair(
            it.question, it.expected_answer, encode_fn, max_seq=cfg.max_seq
        )
        nll, n_tok = _score_target_loss(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            device=device,
        )
        gen_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_probe_int=True,
            decode_fn=decode_fn,
        )
        decoded = decode_fn(gen_ids)
        pred = extract_probe_answer(decoded)
        hit = pred == it.expected_answer
        if hit and decoded.strip() != pred:
            non_bare_hits += 1
        rec = (hit, nll, n_tok)
        buckets["overall"].append(rec)
        buckets[it.difficulty].append(rec)
        by_task[it.task_type].append(rec)

    def _pack(recs: list[tuple[bool, float, int]]) -> dict[str, Any]:
        return _summarize_correct(
            sum(1 for h, _, _ in recs if h),
            len(recs),
            sum(n for _, n, _ in recs),
            sum(t for _, _, t in recs),
        )

    return {
        "reasoning_seed": reasoning_seed,
        "non_bare_hits": non_bare_hits,
        "overall": _pack(buckets["overall"]),
        "shallow": _pack(buckets["shallow"]),
        "deep": _pack(buckets["deep"]),
        "by_task": {k: _pack(by_task[k]) for k in sorted(by_task)},
    }


def eval_probes(
    *,
    model: Any,
    bpe: Any,
    cfg: OrbitLMConfig,
    probes_path: Path,
    device: Any,
    max_new_tokens: int,
    max_shallow_depth: int,
    limit: int | None,
) -> dict[str, Any]:
    assert_not_locked_path(probes_path)
    items = load_probe_items(probes_path)
    if limit is not None:
        items = items[:limit]
    encode_fn = lambda s: list(bpe.encode(s).ids)  # noqa: E731
    decode_fn = lambda ids: bpe.decode(ids)  # noqa: E731

    outcomes: list[dict[str, Any]] = []
    non_bare_hits = 0
    for pr in items:
        prompt_ids, target_ids = encode_probe_pair(
            pr["prompt"], str(pr["target"]), encode_fn, max_seq=cfg.max_seq
        )
        nll, n_tok = _score_target_loss(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            device=device,
        )
        gen_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_probe_int=True,
            decode_fn=decode_fn,
        )
        decoded = decode_fn(gen_ids)
        pred = extract_probe_answer(decoded)
        target_str = str(pr["target"]).strip()
        hit = pred == target_str
        if hit and decoded.strip() != pred:
            non_bare_hits += 1
        outcomes.append(
            {
                "correct": hit,
                "target_nll_sum": nll,
                "target_token_count": n_tok,
            }
        )
    metrics = aggregate_probe_metrics(
        items, outcomes, max_shallow_depth=max_shallow_depth
    )
    return {
        "probes_path": str(probes_path),
        "probes_sha256": sha256_file(probes_path),
        "non_bare_hits": non_bare_hits,
        "metrics": metrics,
    }


def _format_inline_rag_prompt(chunk: Chunk, question: str) -> str:
    """Format a BM25 lookup hit/miss to match ``sft_orbit_lm_gpu.py`` verbatim."""
    q_line = question.strip()
    if not q_line.lower().startswith("question:"):
        q_line = f"Question: {q_line}"
    if chunk.source == "miss":
        return f"Context: (no matching record)\n{q_line}"
    return f"Context: {chunk.text}\n{q_line}"


def eval_rag_stress(
    *,
    model: Any,
    bpe: Any,
    cfg: OrbitLMConfig,
    device: Any,
    corpus_path: Path | None,
    n_matched: int,
    n_paraphrase: int,
    n_abstention: int,
    rag_seed: int,
    abstention_answer: str,
    retrieval_gate: bool,
    max_new_tokens: int,
    limit: int | None = None,
    max_corpus_chunks: int = 1500,
    mem_len: int = 24,
) -> dict[str, Any]:
    """Run eval-only 3-slice Hard-RAG stress test with BM25 inline context."""
    bank_facts, items = build_hard_rag_suite(
        seed=rag_seed,
        n_matched=n_matched,
        n_paraphrase=n_paraphrase,
        n_abstention=n_abstention,
        abstention_answer=abstention_answer,
    )
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        items = items[:limit]

    snippets: list[str] = []
    if corpus_path is not None:
        assert_not_locked_path(corpus_path)
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Missing corpus file: {corpus_path}")
        _, snippets = _load_corpus_tokens_and_snippets(
            corpus_path, bpe, max_corpus_chunks=max_corpus_chunks
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        mem_index = _build_memory_bank(
            store_dir=Path(tmp_dir) / "hard_rag_store",
            corpus_snippets=snippets,
            facts=bank_facts,
            tokenizer=bpe,
            mem_len=mem_len,
            build_store=False,
        )

    encode_fn = lambda s: list(bpe.encode(s).ids)  # noqa: E731
    decode_fn = lambda ids: bpe.decode(ids)  # noqa: E731
    fact_by_id: dict[str, SyntheticFact] = {f.fact_id: f for f in bank_facts}

    all_rows: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in items:
        assert isinstance(item, HardRagItem)
        chunk, _ = mem_index.lookup([item.question], confidence_gate=retrieval_gate)[0]
        rag_prompt = _format_inline_rag_prompt(chunk, item.question)
        prompt_ids, target_ids = encode_probe_pair(
            rag_prompt, item.expected_answer, encode_fn, max_seq=cfg.max_seq
        )
        nll, n_tok = _score_target_loss(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            device=device,
        )
        gen_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_probe_int=True,
            decode_fn=decode_fn,
        )
        decoded = decode_fn(gen_ids)
        hit = fact_answer_match(decoded, item.expected_answer)
        distractor_hit = False
        if item.slice_name == "missing_abstention" and chunk.chunk_id in fact_by_id:
            distractor_hit = fact_answer_match(
                decoded, fact_by_id[chunk.chunk_id].answer
            )
        row = {
            "correct": hit,
            "nll_sum": nll,
            "target_tokens": n_tok,
            "retrieval_hit": (chunk.chunk_id == item.item_id),
            "retrieval_miss": (chunk.source == "miss"),
            "distractor_hallucination": distractor_hit,
        }
        all_rows.append(row)
        by_slice[item.slice_name].append(row)

    def _pack(
        rows: list[dict[str, Any]],
        *,
        include_retrieval: bool = False,
        include_distractor: bool = False,
    ) -> dict[str, Any]:
        out = _summarize_correct(
            sum(1 for r in rows if r["correct"]),
            len(rows),
            sum(float(r["nll_sum"]) for r in rows),
            sum(int(r["target_tokens"]) for r in rows),
        )
        if include_retrieval:
            ret_hits = sum(1 for r in rows if r["retrieval_hit"])
            out["retrieval_hits"] = ret_hits
            out["retrieval_recall_at_1_pct"] = round(
                100.0 * ret_hits / max(len(rows), 1), 2
            )
        if include_distractor:
            halluc = sum(1 for r in rows if r["distractor_hallucination"])
            h_lo, h_hi = wilson_ci(halluc, len(rows)) if rows else (0.0, 0.0)
            misses = sum(1 for r in rows if r["retrieval_miss"])
            out["distractor_hallucinations"] = halluc
            out["distractor_hallucination_pct"] = round(
                100.0 * halluc / max(len(rows), 1), 2
            )
            out["distractor_wilson_ci_95_pct"] = [round(h_lo, 2), round(h_hi, 2)]
            out["retrieval_misses"] = misses
            out["retrieval_miss_pct"] = round(100.0 * misses / max(len(rows), 1), 2)
        return out

    return {
        "rag_seed": rag_seed,
        "abstention_answer": abstention_answer,
        "retrieval_gate": retrieval_gate,
        "bank_facts": len(bank_facts),
        "corpus_distractor_chunks": len(snippets),
        "items_evaluated": len(all_rows),
        "overall": _pack(all_rows),
        "by_slice": {
            slice_name: _pack(
                slice_rows,
                include_retrieval=(
                    slice_name in ("matched_unseen", "paraphrase_unseen")
                ),
                include_distractor=(slice_name == "missing_abstention"),
            )
            for slice_name, slice_rows in by_slice.items()
        },
    }


def run_rag_chat(
    *,
    model: Any,
    bpe: Any,
    cfg: OrbitLMConfig,
    device: Any,
    device_name: str,
    ckpt_step: int,
    corpus_path: Path | None,
    include_synthetic_facts: bool,
    fact_seed: int,
    n_seen_facts: int,
    n_unseen_facts: int,
    mem_len: int,
    retrieval_gate: bool,
    max_new_tokens: int,
    temperature: float,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Interactive terminal REPL with BM25 inline-RAG context lookup."""
    mem_index, bank_mode = _prepare_memory_index(
        tokenizer=bpe,
        mem_len=mem_len,
        corpus_path=corpus_path,
        include_synthetic_facts=include_synthetic_facts,
        fact_seed=fact_seed,
        n_seen_facts=n_seen_facts,
        n_unseen_facts=n_unseen_facts,
    )
    decode_fn = lambda ids: bpe.decode(ids)  # noqa: E731
    output_fn(
        f"Loaded {cfg.arm_name} (step={ckpt_step}, device={device_name}, "
        f"bank={bank_mode}, gate={retrieval_gate}). Type 'exit' or 'quit' to stop."
    )
    turns = 0
    while True:
        try:
            user_text = input_fn("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            break
        if not user_text or user_text.lower() in {"exit", "quit"}:
            break
        chunk, _ = mem_index.lookup([user_text], confidence_gate=retrieval_gate)[0]
        rag_prompt = _format_inline_rag_prompt(chunk, user_text)
        prompt_ids = list(bpe.encode(rag_prompt).ids)
        gen_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_on_probe_int=True,
            decode_fn=decode_fn,
        )
        answer = decode_fn(gen_ids).split("\n", 1)[0].strip()
        output_fn(f"Kestrel> {answer} [hit={chunk.chunk_id} ({chunk.source})]")
        turns += 1
    return turns


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("domains", "reasoning", "probes", "rag_stress", "ask", "chat"),
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--heldout", action="append", default=[], help="NAME=PATH (repeatable)"
    )
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--max-seqs",
        type=int,
        default=160,
        help="Max sequential windows per held-out domain (0 = all)",
    )
    parser.add_argument("--probes", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--max-shallow-depth", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-shallow", type=int, default=100)
    parser.add_argument("--n-deep", type=int, default=100)
    parser.add_argument("--reasoning-seed", type=int, default=20260701)
    parser.add_argument("--n-matched", type=int, default=100)
    parser.add_argument("--n-paraphrase", type=int, default=100)
    parser.add_argument("--n-abstention", type=int, default=100)
    parser.add_argument("--rag-seed", type=int, default=20260301)
    parser.add_argument("--abstention-answer", type=str, default="Unknown")
    parser.add_argument("--retrieval-gate", action="store_true")
    parser.add_argument("--include-synthetic-facts", action="store_true")
    parser.add_argument("--fact-seed", type=int, default=20260102 + 100)
    parser.add_argument("--n-seen-facts", type=int, default=20000)
    parser.add_argument("--n-unseen-facts", type=int, default=500)
    parser.add_argument("--mem-len", type=int, default=24)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model, bpe, cfg, step, tokens_seen, device, device_name = load_orbit_lm_checkpoint(
        ckpt_path=args.ckpt,
        tokenizer_path=args.bpe_tokenizer,
        fp16=args.fp16,
        bf16=args.bf16,
        cpu=args.cpu,
    )
    eff_seq_len = args.seq_len if args.seq_len is not None else cfg.max_seq

    payload: dict[str, Any] = {
        "step": f"eval_orbit_lm_gpu_{args.mode}",
        "eval_only": True,
        "git_commit": _git_rev(),
        "device_name": device_name,
        "arm": cfg.arm_name,
        "ckpt_step": step,
        "tokens_seen": tokens_seen,
        "config": asdict(cfg),
        "config_hash": cfg.config_hash,
        "unique_params": count_expected_params(cfg),
        "est_flops_per_token_6nd": estimate_flops_per_token(cfg),
        "inputs": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": sha256_file(args.ckpt),
            "tokenizer": str(args.bpe_tokenizer),
            "tokenizer_sha256": sha256_file(args.bpe_tokenizer),
        },
    }

    if args.mode == "domains":
        heldout_specs = [_parse_heldout_spec(raw) for raw in args.heldout]
        payload["domains"] = eval_domains(
            model=model,
            cfg=cfg,
            heldout_specs=heldout_specs,
            seq_len=eff_seq_len,
            max_seqs=args.max_seqs,
            device=device,
        )
    elif args.mode == "reasoning":
        payload.update(
            eval_reasoning(
                model=model,
                bpe=bpe,
                cfg=cfg,
                device=device,
                n_shallow=args.n_shallow,
                n_deep=args.n_deep,
                reasoning_seed=args.reasoning_seed,
                max_new_tokens=args.max_new_tokens,
            )
        )
    elif args.mode == "probes":
        if args.probes is None:
            raise ValueError("--probes PATH is required for --mode probes")
        payload.update(
            eval_probes(
                model=model,
                bpe=bpe,
                cfg=cfg,
                probes_path=args.probes,
                device=device,
                max_new_tokens=args.max_new_tokens,
                max_shallow_depth=args.max_shallow_depth,
                limit=args.limit,
            )
        )
    elif args.mode == "rag_stress":
        if args.corpus is not None:
            assert_not_locked_path(args.corpus)
            payload["inputs"]["corpus"] = str(args.corpus)
            payload["inputs"]["corpus_sha256"] = sha256_file(args.corpus)
        payload.update(
            eval_rag_stress(
                model=model,
                bpe=bpe,
                cfg=cfg,
                device=device,
                corpus_path=args.corpus,
                n_matched=args.n_matched,
                n_paraphrase=args.n_paraphrase,
                n_abstention=args.n_abstention,
                rag_seed=args.rag_seed,
                abstention_answer=args.abstention_answer,
                retrieval_gate=args.retrieval_gate,
                max_new_tokens=args.max_new_tokens,
                limit=args.limit,
                mem_len=args.mem_len,
            )
        )
    elif args.mode == "chat":
        run_rag_chat(
            model=model,
            bpe=bpe,
            cfg=cfg,
            device=device,
            device_name=device_name,
            ckpt_step=step,
            corpus_path=args.corpus,
            include_synthetic_facts=args.include_synthetic_facts,
            fact_seed=args.fact_seed,
            n_seen_facts=args.n_seen_facts,
            n_unseen_facts=args.n_unseen_facts,
            mem_len=args.mem_len,
            retrieval_gate=args.retrieval_gate,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        return
    elif args.mode == "ask":
        if not args.prompt:
            raise ValueError("--prompt TEXT is required for --mode ask")
        prompt_ids = list(bpe.encode(args.prompt).ids)
        gen_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=prompt_ids,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        completion = bpe.decode(gen_ids)
        payload["prompt_sha256"] = hashlib.sha256(
            args.prompt.encode("utf-8")
        ).hexdigest()
        payload["completion"] = completion

    payload["wall_time_sec"] = round(time.perf_counter() - t0, 2)
    text = json.dumps(payload, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        LOGGER.info("Wrote %s (%.2fs)", args.out, payload["wall_time_sec"])
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
