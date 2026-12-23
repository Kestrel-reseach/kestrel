#!/usr/bin/env python3
"""Evaluate Orbit-Memory checkpoints on Suite v3 depth probes or run local RAG chat.

Supports four modes on saved O2 / B1_retrieval / Orbit_Memory checkpoints:
  - probes: eval-only Suite v3 depth-probe accuracy, target loss, and per-depth
    loop / memory telemetry across depths 2..12 (locked splits rejected).
  - rag_stress: eval-only 3-slice Hard-RAG gate stress test (matched_unseen,
    paraphrase_unseen, and missing_abstention + distractor hallucination rate).
  - ask: single-prompt grounded generation with BM25 KnowledgeStore lookup.
  - chat: interactive terminal RAG chat loop with per-turn loop/memory stats.
"""

from __future__ import annotations

import argparse
import contextlib
import json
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
from kestrel.orbit_core import OrbitConfig  # noqa: E402
from kestrel.orbit_memory import (  # noqa: E402
    VARIANTS,
    FastMemoryIndex,
    HardRagItem,
    SyntheticFact,
    build_hard_rag_suite,
    build_orbit_memory_model,
    build_reasoning_eval_suite,
    build_synthetic_fact_dataset,
    effective_eval_flops_per_token,
    fact_answer_match,
    variant_memory_accounting,
)
from kestrel.orbit_probes import (  # noqa: E402
    aggregate_probe_metrics,
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
)
from scripts.eval_orbit_probes import _extract_state_dict, _sha256_file  # noqa: E402
from scripts.run_phase1_validation import (  # noqa: E402
    _git_rev,
    _private_dir,
    wilson_ci,
)
from scripts.train_orbit_memory import (  # noqa: E402
    _build_memory_bank,
    _load_corpus_tokens_and_snippets,
)
from scripts.train_orbit_pilot import resolve_d_ff  # noqa: E402


def _strip_ddp_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :]: val for key, val in state_dict.items()}
    return state_dict


def _resolve_n_heads(
    d_model: int, saved_cfg: dict[str, Any], n_heads: int | None
) -> int:
    if n_heads is not None:
        return n_heads
    if saved_cfg.get("n_heads") is not None:
        return int(saved_cfg["n_heads"])
    if d_model >= 128 and d_model % 64 == 0:
        return d_model // 64
    for cand in (2, 4, 8, 1):
        if d_model % cand == 0:
            return cand
    return 1


def load_orbit_memory_checkpoint(
    *,
    ckpt_path: Path,
    tokenizer_path: Path,
    variant: str | None = None,
    d_model: int | None = None,
    d_ff: int | None = None,
    n_layers: int | None = None,
    n_heads: int | None = None,
    loop_count: int | None = None,
    max_seq: int | None = None,
    bf16: bool = False,
    fp16: bool = False,
    use_checkpoint: bool = False,
) -> tuple[Any, Any, OrbitConfig, str, int | None, str, str]:
    """Load and validate an Orbit-Memory / O2 / B1_retrieval checkpoint."""
    import torch
    from tokenizers import Tokenizer

    for path in (ckpt_path, tokenizer_path):
        assert_not_locked_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input file: {path}")
    if bf16 and fp16:
        raise ValueError("Specify at most one of bf16 or fp16")

    bpe = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(bpe.get_vocab_size())
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict, ckpt_step = _extract_state_dict(ckpt, ckpt_path)
    state_dict = _strip_ddp_prefix(state_dict)
    saved_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    saved_cfg = saved_cfg if isinstance(saved_cfg, dict) else {}

    eff_variant = variant or saved_cfg.get("variant") or "Orbit_Memory"
    if eff_variant not in VARIANTS:
        raise ValueError(f"Unknown variant {eff_variant!r}; expected {VARIANTS}")
    if variant and saved_cfg.get("variant") and variant != saved_cfg.get("variant"):
        raise ValueError(
            f"Variant mismatch: cli={variant!r} vs ckpt={saved_cfg.get('variant')!r}"
        )

    eff_d_model = d_model if d_model is not None else int(saved_cfg.get("d_model", 768))
    eff_n_layers = (
        n_layers if n_layers is not None else int(saved_cfg.get("n_layers", 14))
    )
    eff_loop_count = (
        loop_count if loop_count is not None else int(saved_cfg.get("loop_count", 6))
    )
    eff_max_seq = max_seq if max_seq is not None else int(saved_cfg.get("seq_len", 512))
    eff_d_ff = resolve_d_ff(
        eff_d_model, d_ff if d_ff is not None else saved_cfg.get("d_ff")
    )
    eff_n_heads = _resolve_n_heads(eff_d_model, saved_cfg, n_heads)

    eff_arch = str(saved_cfg.get("arch") or "legacy")
    eff_n_kv_heads = (
        int(saved_cfg["n_kv_heads"])
        if saved_cfg.get("n_kv_heads") is not None
        else None
    )
    eff_rope_theta = float(saved_cfg.get("rope_theta", 10000.0))

    if "embed.weight" not in state_dict:
        raise ValueError(f"Checkpoint {ckpt_path} missing embed.weight")
    ckpt_vocab, ckpt_d_model = state_dict["embed.weight"].shape
    if (ckpt_vocab, ckpt_d_model) != (vocab_size, eff_d_model):
        raise ValueError(
            "Checkpoint shape mismatch against tokenizer/config: "
            f"ckpt embed=({ckpt_vocab}, {ckpt_d_model}) "
            f"vs tokenizer/config vocab={vocab_size} d_model={eff_d_model}"
        )
    if eff_arch == "legacy":
        if "pos.weight" not in state_dict:
            raise ValueError(f"Legacy checkpoint {ckpt_path} missing pos.weight")
        ckpt_max_seq, ckpt_pos_d = state_dict["pos.weight"].shape
        if (ckpt_pos_d, ckpt_max_seq) != (eff_d_model, eff_max_seq):
            raise ValueError(
                "Checkpoint pos.weight mismatch against config: "
                f"ckpt pos=({ckpt_max_seq}, {ckpt_pos_d}) "
                f"vs d_model={eff_d_model} max_seq={eff_max_seq}"
            )
    elif "pos.weight" in state_dict:
        raise ValueError(f"Modern checkpoint {ckpt_path} unexpectedly has pos.weight")

    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=eff_d_model,
        d_ff=eff_d_ff,
        n_layers_total=eff_n_layers,
        n_heads=eff_n_heads,
        max_seq=eff_max_seq,
        loop_count=eff_loop_count,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    eff_halt_mode = str(saved_cfg.get("halt_mode") or "linear")
    eff_halt_norm = bool(saved_cfg.get("halt_norm", False))
    model = build_orbit_memory_model(
        cfg,
        eff_variant,
        use_checkpoint=use_checkpoint,
        halt_mode=eff_halt_mode,
        halt_norm=eff_halt_norm,
        arch=eff_arch,
        n_kv_heads=eff_n_kv_heads,
        rope_theta=eff_rope_theta,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return model, bpe, cfg, eff_variant, ckpt_step, device, device_name


def _prepare_memory_index(
    *,
    tokenizer: Any,
    mem_len: int,
    corpus_path: Path | None = None,
    include_synthetic_facts: bool = False,
    fact_seed: int = 20260102 + 100,
    n_seen_facts: int = 800,
    n_unseen_facts: int = 200,
    store_dir: Path | None = None,
) -> tuple[FastMemoryIndex, str]:
    snippets: list[str] = []
    if corpus_path is not None:
        assert_not_locked_path(corpus_path)
        _, snippets = _load_corpus_tokens_and_snippets(
            corpus_path, tokenizer, max_corpus_chunks=1500
        )

    facts = []
    if include_synthetic_facts:
        seen, unseen = build_synthetic_fact_dataset(
            seed=fact_seed, n_seen=n_seen_facts, n_unseen=n_unseen_facts
        )
        facts = seen + unseen

    if not snippets and not facts:
        with tempfile.TemporaryDirectory() as tmp_dir:
            idx = FastMemoryIndex(
                store_dir=Path(tmp_dir) / "empty_store",
                chunks=[Chunk(chunk_id="empty", text="context", source="empty")],
                chunk_token_ids=[[0]],
                mem_len=mem_len,
                build_store=False,
            )
        return idx, "empty"

    if store_dir is None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            idx = _build_memory_bank(
                store_dir=Path(tmp_dir) / "eval_store",
                corpus_snippets=snippets,
                facts=facts,
                tokenizer=tokenizer,
                mem_len=mem_len,
                build_store=False,
            )
        return idx, "in_memory"

    idx = _build_memory_bank(
        store_dir=store_dir,
        corpus_snippets=snippets,
        facts=facts,
        tokenizer=tokenizer,
        mem_len=mem_len,
        build_store=True,
    )
    return idx, "disk_backed"


def _autocast_ctx(*, bf16: bool, fp16: bool, device: str) -> Any:
    import torch

    if bf16 and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if fp16 and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _score_and_generate_item(
    *,
    model: Any,
    tokenizer: Any,
    cfg: OrbitConfig,
    mem_index: FastMemoryIndex,
    prompt: str,
    target: str,
    device: str,
    max_new_tokens: int,
    stop_on_probe_int: bool = False,
    retrieval_gate: bool = False,
) -> dict[str, Any]:
    """Compute target NLL, greedy decoded text, and loop/memory telemetry."""
    import torch
    import torch.nn.functional as F

    def encode_fn(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text).ids]

    prompt_ids, target_ids = encode_probe_pair(
        prompt, target, encode_fn, max_seq=cfg.max_seq
    )
    chunk, mem_ids = mem_index.lookup([prompt], confidence_gate=retrieval_gate)[0]
    mem_t = torch.tensor([mem_ids], device=device, dtype=torch.long)
    full_ids = prompt_ids + target_ids
    full_t = torch.tensor([full_ids], device=device, dtype=torch.long)
    logits, stats = model(full_t, mem_idx=mem_t)
    start = len(prompt_ids) - 1
    end = len(full_ids) - 1
    nll_sum = float(
        F.cross_entropy(
            logits[0, start:end].float(),
            torch.tensor(target_ids, device=device, dtype=torch.long),
            reduction="sum",
        ).item()
    )

    gen_ids: list[int] = []
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    steps_left = min(max_new_tokens, cfg.max_seq - len(prompt_ids))
    for _ in range(steps_left):
        step_logits, _ = model(cur, mem_idx=mem_t)
        next_tok = int(torch.argmax(step_logits[0, -1]).item())
        gen_ids.append(next_tok)
        cur = torch.cat(
            [cur, torch.tensor([[next_tok]], device=device, dtype=torch.long)],
            dim=1,
        )
        decoded = tokenizer.decode(gen_ids)
        if stop_on_probe_int:
            if "\n" in decoded and extract_probe_answer(decoded):
                break
        elif "\n" in decoded:
            break

    token_loops = stats.get("eval_token_loops")
    if token_loops is not None and end > start:
        target_loops = float(token_loops[0, start:end].mean().item())
    else:
        target_loops = float(stats["eval_executed_loops"])

    return {
        "decoded": tokenizer.decode(gen_ids),
        "nll_sum": nll_sum,
        "target_token_count": len(target_ids),
        "loops": float(stats["eval_executed_loops"]),
        "target_loops": target_loops,
        "mem_rate": float(stats["eval_mem_rate"]),
        "chunk": chunk,
    }


def _summarize_telemetry(
    rows: list[dict[str, Any]],
    cfg: OrbitConfig,
    variant: str,
    *,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> dict[str, Any]:
    mean_loops = round(sum(r["loops"] for r in rows) / max(len(rows), 1), 4)
    mean_mem = round(sum(r["mem_rate"] for r in rows) / max(len(rows), 1), 4)
    summary = {
        "items": len(rows),
        "mean_executed_loops": mean_loops,
        "mem_read_rate": mean_mem,
        "effective_flops_per_token": effective_eval_flops_per_token(
            cfg,
            variant,
            executed_loops=mean_loops,
            mem_rate=mean_mem,
            arch=arch,
            n_kv_heads=n_kv_heads,
        ),
    }
    if rows and "target_loops" in rows[0]:
        summary["mean_target_loops"] = round(
            sum(r["target_loops"] for r in rows) / len(rows), 4
        )
    return summary


def evaluate_orbit_memory_on_probes(
    *,
    ckpt_path: Path,
    probes_path: Path,
    tokenizer_path: Path,
    variant: str | None = None,
    corpus_path: Path | None = None,
    d_model: int | None = None,
    d_ff: int | None = None,
    n_layers: int | None = None,
    n_heads: int | None = None,
    loop_count: int | None = None,
    max_seq: int | None = None,
    mem_len: int = 24,
    max_new_tokens: int = 16,
    max_shallow_depth: int = 4,
    bf16: bool = False,
    fp16: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run eval-only Suite v3 depth-probe scoring on a saved Orbit-Memory checkpoint."""
    import torch

    assert_not_locked_path(probes_path)
    items = load_probe_items(probes_path)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        items = items[:limit]

    model, bpe, cfg, eff_variant, ckpt_step, device, device_name = (
        load_orbit_memory_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            variant=variant,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            n_heads=n_heads,
            loop_count=loop_count,
            max_seq=max_seq,
            bf16=bf16,
            fp16=fp16,
        )
    )
    mem_index, bank_mode = _prepare_memory_index(
        tokenizer=bpe, mem_len=mem_len, corpus_path=corpus_path
    )

    autocast_ctx = _autocast_ctx(bf16=bf16, fp16=fp16, device=device)

    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    telem_rows: list[dict[str, Any]] = []
    by_depth_telem: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_type_telem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shallow_telem: list[dict[str, Any]] = []
    deep_telem: list[dict[str, Any]] = []

    with torch.inference_mode(), autocast_ctx:
        for item in items:
            scored = _score_and_generate_item(
                model=model,
                tokenizer=bpe,
                cfg=cfg,
                mem_index=mem_index,
                prompt=str(item["prompt"]),
                target=str(item["target"]),
                device=device,
                max_new_tokens=max_new_tokens,
                stop_on_probe_int=True,
            )
            pred = extract_probe_answer(scored["decoded"])
            outcomes.append(
                {
                    "correct": pred == str(item["target"]).strip(),
                    "target_nll_sum": scored["nll_sum"],
                    "target_token_count": scored["target_token_count"],
                }
            )
            t_row = {
                "loops": scored["loops"],
                "target_loops": scored["target_loops"],
                "mem_rate": scored["mem_rate"],
            }
            depth = int(item["depth"])
            probe_type = str(item["probe_type"])
            telem_rows.append(t_row)
            by_depth_telem[depth].append(t_row)
            by_type_telem[probe_type].append(t_row)
            if depth <= max_shallow_depth:
                shallow_telem.append(t_row)
            else:
                deep_telem.append(t_row)

    wall_time_sec = round(time.perf_counter() - t0, 2)
    return {
        "step": "orbit_memory_depth_probes",
        "eval_only": True,
        "git_commit": _git_rev(REPO_ROOT),
        "variant": eff_variant,
        "device": device,
        "device_name": device_name,
        "bf16": bool(bf16 and device.startswith("cuda")),
        "fp16": bool(fp16 and device.startswith("cuda")),
        "wall_time_sec": wall_time_sec,
        "memory_bank_mode": bank_mode,
        "inputs": {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "ckpt_step": ckpt_step,
            "probes": str(probes_path),
            "probes_sha256": _sha256_file(probes_path),
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha256": _sha256_file(tokenizer_path),
        },
        "config": {
            "vocab": cfg.vocab,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "n_layers": cfg.n_layers_total,
            "n_heads": cfg.n_heads,
            "loop_count": cfg.loop_count,
            "max_seq": cfg.max_seq,
            "mem_len": mem_len,
            "max_new_tokens": max_new_tokens,
            "max_shallow_depth": max_shallow_depth,
            "probes_evaluated": len(items),
        },
        "accounting": variant_memory_accounting(
            cfg,
            eff_variant,
            arch=getattr(model, "arch", "legacy"),
            n_kv_heads=getattr(model, "n_kv_heads", None),
        ),
        "metrics": aggregate_probe_metrics(
            items, outcomes, max_shallow_depth=max_shallow_depth
        ),
        "loop_telemetry": {
            "overall": _summarize_telemetry(
                telem_rows,
                cfg,
                eff_variant,
                arch=getattr(model, "arch", "legacy"),
                n_kv_heads=getattr(model, "n_kv_heads", None),
            ),
            "shallow_in_dist": _summarize_telemetry(
                shallow_telem,
                cfg,
                eff_variant,
                arch=getattr(model, "arch", "legacy"),
                n_kv_heads=getattr(model, "n_kv_heads", None),
            ),
            "deep_extrapolation": _summarize_telemetry(
                deep_telem,
                cfg,
                eff_variant,
                arch=getattr(model, "arch", "legacy"),
                n_kv_heads=getattr(model, "n_kv_heads", None),
            ),
            "by_depth": {
                str(d): _summarize_telemetry(
                    by_depth_telem[d],
                    cfg,
                    eff_variant,
                    arch=getattr(model, "arch", "legacy"),
                    n_kv_heads=getattr(model, "n_kv_heads", None),
                )
                for d in sorted(by_depth_telem)
            },
            "by_type": {
                t: _summarize_telemetry(
                    by_type_telem[t],
                    cfg,
                    eff_variant,
                    arch=getattr(model, "arch", "legacy"),
                    n_kv_heads=getattr(model, "n_kv_heads", None),
                )
                for t in sorted(by_type_telem)
            },
        },
        "note": (
            "Eval-only Suite v3 depth-probe read on Orbit-Memory weights; "
            "no gradient updates and no locked split touched."
        ),
    }


def _summarize_rag_slice(
    rows: list[dict[str, Any]],
    cfg: OrbitConfig,
    variant: str,
    *,
    include_distractor: bool = False,
    include_retrieval: bool = False,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> dict[str, Any]:
    items = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    tok_count = sum(int(r["target_token_count"]) for r in rows)
    nll_sum = sum(float(r["nll_sum"]) for r in rows)
    ci_low, ci_high = wilson_ci(correct, items)
    telem = _summarize_telemetry(rows, cfg, variant, arch=arch, n_kv_heads=n_kv_heads)
    summary: dict[str, Any] = {
        "items": items,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(items, 1), 2),
        "ci_low_pct": ci_low,
        "ci_high_pct": ci_high,
        "target_tokens": tok_count,
        "mean_target_loss": round(nll_sum / max(tok_count, 1), 4),
        "mean_executed_loops": telem["mean_executed_loops"],
        "mem_read_rate": telem["mem_read_rate"],
        "effective_flops_per_token": telem["effective_flops_per_token"],
    }
    if include_retrieval:
        ret_hits = sum(1 for r in rows if r.get("retrieval_hit"))
        summary["retrieval_hits"] = ret_hits
        summary["retrieval_recall_at_1_pct"] = round(
            100.0 * ret_hits / max(items, 1), 2
        )
    if include_distractor:
        halluc = sum(1 for r in rows if r.get("distractor_hallucination"))
        h_low, h_high = wilson_ci(halluc, items)
        summary["distractor_hallucinations"] = halluc
        summary["distractor_hallucination_pct"] = round(
            100.0 * halluc / max(items, 1), 2
        )
        summary["distractor_ci_low_pct"] = h_low
        summary["distractor_ci_high_pct"] = h_high
        misses = sum(1 for r in rows if r.get("retrieval_miss"))
        summary["retrieval_misses"] = misses
        summary["retrieval_miss_pct"] = round(100.0 * misses / max(items, 1), 2)
    return summary


def score_loaded_model_on_rag_stress(
    *,
    model: Any,
    tokenizer: Any,
    cfg: OrbitConfig,
    variant: str,
    device: str,
    corpus_path: Path | None = None,
    mem_len: int = 24,
    max_new_tokens: int = 16,
    n_matched: int = 100,
    n_paraphrase: int = 100,
    n_abstention: int = 100,
    rag_seed: int = 20260301,
    abstention_answer: str = "Unknown",
    retrieval_gate: bool = False,
    bf16: bool = False,
    fp16: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run eval-only 3-slice Hard-RAG stress benchmark on an already-loaded model."""
    import torch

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
        _, snippets = _load_corpus_tokens_and_snippets(
            corpus_path, tokenizer, max_corpus_chunks=1500
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        mem_index = _build_memory_bank(
            store_dir=Path(tmp_dir) / "hard_rag_store",
            corpus_snippets=snippets,
            facts=bank_facts,
            tokenizer=tokenizer,
            mem_len=mem_len,
            build_store=False,
        )

    fact_by_id: dict[str, SyntheticFact] = {f.fact_id: f for f in bank_facts}
    was_training = bool(model.training)
    model.eval()
    rows_all: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t0 = time.perf_counter()

    with torch.inference_mode(), _autocast_ctx(bf16=bf16, fp16=fp16, device=device):
        for item in items:
            assert isinstance(item, HardRagItem)
            scored = _score_and_generate_item(
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                mem_index=mem_index,
                prompt=item.question,
                target=item.expected_answer,
                device=device,
                max_new_tokens=max_new_tokens,
                stop_on_probe_int=False,
                retrieval_gate=retrieval_gate,
            )
            chunk = scored["chunk"]
            distractor_hit = False
            if item.slice_name == "missing_abstention" and chunk.chunk_id in fact_by_id:
                distractor_hit = fact_answer_match(
                    scored["decoded"], fact_by_id[chunk.chunk_id].answer
                )
            row = {
                "correct": fact_answer_match(scored["decoded"], item.expected_answer),
                "nll_sum": scored["nll_sum"],
                "target_token_count": scored["target_token_count"],
                "loops": scored["loops"],
                "mem_rate": scored["mem_rate"],
                "retrieval_hit": (chunk.chunk_id == item.item_id),
                "retrieval_miss": (chunk.source == "miss"),
                "distractor_hallucination": distractor_hit,
            }
            rows_all.append(row)
            by_slice[item.slice_name].append(row)

    if was_training:
        model.train()

    m_arch = getattr(model, "arch", "legacy")
    m_kv = getattr(model, "n_kv_heads", None)
    return {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "bank_facts": len(bank_facts),
        "corpus_distractor_chunks": len(snippets),
        "items_evaluated": len(rows_all),
        "overall": _summarize_rag_slice(
            rows_all, cfg, variant, arch=m_arch, n_kv_heads=m_kv
        ),
        "by_slice": {
            slice_name: _summarize_rag_slice(
                slice_rows,
                cfg,
                variant,
                include_distractor=(slice_name == "missing_abstention"),
                include_retrieval=(
                    slice_name in ("matched_unseen", "paraphrase_unseen")
                ),
                arch=m_arch,
                n_kv_heads=m_kv,
            )
            for slice_name, slice_rows in by_slice.items()
        },
    }


def evaluate_orbit_memory_on_rag_stress(
    *,
    ckpt_path: Path,
    tokenizer_path: Path,
    variant: str | None = None,
    corpus_path: Path | None = None,
    d_model: int | None = None,
    d_ff: int | None = None,
    n_layers: int | None = None,
    n_heads: int | None = None,
    loop_count: int | None = None,
    max_seq: int | None = None,
    mem_len: int = 24,
    max_new_tokens: int = 16,
    n_matched: int = 100,
    n_paraphrase: int = 100,
    n_abstention: int = 100,
    rag_seed: int = 20260301,
    abstention_answer: str = "Unknown",
    retrieval_gate: bool = False,
    bf16: bool = False,
    fp16: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Load an Orbit-Memory checkpoint and run the 3-slice Hard-RAG stress test."""
    model, bpe, cfg, eff_variant, ckpt_step, device, device_name = (
        load_orbit_memory_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            variant=variant,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            n_heads=n_heads,
            loop_count=loop_count,
            max_seq=max_seq,
            bf16=bf16,
            fp16=fp16,
        )
    )
    metrics = score_loaded_model_on_rag_stress(
        model=model,
        tokenizer=bpe,
        cfg=cfg,
        variant=eff_variant,
        device=device,
        corpus_path=corpus_path,
        mem_len=mem_len,
        max_new_tokens=max_new_tokens,
        n_matched=n_matched,
        n_paraphrase=n_paraphrase,
        n_abstention=n_abstention,
        rag_seed=rag_seed,
        abstention_answer=abstention_answer,
        retrieval_gate=retrieval_gate,
        bf16=bf16,
        fp16=fp16,
        limit=limit,
    )
    return {
        "step": "orbit_memory_hard_rag_stress",
        "eval_only": True,
        "git_commit": _git_rev(REPO_ROOT),
        "variant": eff_variant,
        "device": device,
        "device_name": device_name,
        "bf16": bool(bf16 and device.startswith("cuda")),
        "fp16": bool(fp16 and device.startswith("cuda")),
        "inputs": {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "ckpt_step": ckpt_step,
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha256": _sha256_file(tokenizer_path),
            "corpus": str(corpus_path) if corpus_path is not None else None,
        },
        "config": {
            "vocab": cfg.vocab,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "n_layers": cfg.n_layers_total,
            "n_heads": cfg.n_heads,
            "loop_count": cfg.loop_count,
            "max_seq": cfg.max_seq,
            "mem_len": mem_len,
            "max_new_tokens": max_new_tokens,
            "rag_seed": rag_seed,
            "n_matched": n_matched,
            "n_paraphrase": n_paraphrase,
            "n_abstention": n_abstention,
            "abstention_answer": abstention_answer,
            "retrieval_gate": retrieval_gate,
        },
        "accounting": variant_memory_accounting(
            cfg,
            eff_variant,
            arch=getattr(model, "arch", "legacy"),
            n_kv_heads=getattr(model, "n_kv_heads", None),
        ),
        **metrics,
        "note": (
            "Eval-only 3-slice Hard-RAG stress test (matched_unseen, paraphrase_unseen, "
            "missing_abstention); no gradient updates and no locked split touched."
        ),
    }


def _aggregate_reasoning_slice(
    rows: list[dict[str, Any]],
    cfg: OrbitConfig,
    variant: str,
    *,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    tok_total = sum(r["target_token_count"] for r in rows)
    nll_total = sum(r["nll_sum"] for r in rows)
    ci_lo, ci_hi = wilson_ci(correct, n) if n else (0.0, 0.0)
    telem = _summarize_telemetry(rows, cfg, variant, arch=arch, n_kv_heads=n_kv_heads)
    return {
        "items": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(n, 1), 2),
        "wilson_ci_95_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        "target_tokens": tok_total,
        "mean_target_loss": round(nll_total / max(tok_total, 1), 4),
        "mean_executed_loops": telem["mean_executed_loops"],
        "mean_target_loops": telem.get(
            "mean_target_loops", telem["mean_executed_loops"]
        ),
        "mem_read_rate": telem["mem_read_rate"],
        "effective_flops_per_token": telem["effective_flops_per_token"],
    }


def score_loaded_model_on_reasoning_suite(
    *,
    model: Any,
    tokenizer: Any,
    cfg: OrbitConfig,
    variant: str,
    device: str,
    mem_len: int = 24,
    max_new_tokens: int = 12,
    n_shallow: int = 100,
    n_deep: int = 100,
    reasoning_seed: int = 20260701,
    retrieval_gate: bool = True,
    bf16: bool = False,
    fp16: bool = False,
) -> dict[str, Any]:
    """Score a loaded model on the disjoint shallow-vs-deep reasoning eval suite."""
    import torch

    items = build_reasoning_eval_suite(
        seed=reasoning_seed, n_shallow=n_shallow, n_deep=n_deep
    )
    mem_index, _ = _prepare_memory_index(tokenizer=tokenizer, mem_len=mem_len)
    was_training = bool(model.training)
    model.eval()
    autocast_ctx = _autocast_ctx(bf16=bf16, fp16=fp16, device=device)

    all_rows: list[dict[str, Any]] = []
    by_diff: dict[str, list[dict[str, Any]]] = {"shallow": [], "deep": []}
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    t0 = time.perf_counter()
    try:
        with torch.inference_mode(), autocast_ctx:
            for item in items:
                scored = _score_and_generate_item(
                    model=model,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    mem_index=mem_index,
                    prompt=item.question,
                    target=item.expected_answer,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    stop_on_probe_int=True,
                    retrieval_gate=retrieval_gate,
                )
                pred = extract_probe_answer(scored["decoded"])
                row = {
                    "correct": pred == item.expected_answer,
                    "nll_sum": scored["nll_sum"],
                    "target_token_count": scored["target_token_count"],
                    "loops": scored["loops"],
                    "target_loops": scored["target_loops"],
                    "mem_rate": scored["mem_rate"],
                }
                all_rows.append(row)
                by_diff[item.difficulty].append(row)
                by_task[item.task_type].append(row)
    finally:
        if was_training:
            model.train()

    m_arch = getattr(model, "arch", "legacy")
    m_kv = getattr(model, "n_kv_heads", None)
    shallow_s = _aggregate_reasoning_slice(
        by_diff["shallow"], cfg, variant, arch=m_arch, n_kv_heads=m_kv
    )
    deep_s = _aggregate_reasoning_slice(
        by_diff["deep"], cfg, variant, arch=m_arch, n_kv_heads=m_kv
    )
    return {
        "eval_only": True,
        "reasoning_seed": reasoning_seed,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "overall": _aggregate_reasoning_slice(
            all_rows, cfg, variant, arch=m_arch, n_kv_heads=m_kv
        ),
        "shallow": shallow_s,
        "deep": deep_s,
        "deep_minus_shallow_loops": round(
            deep_s["mean_executed_loops"] - shallow_s["mean_executed_loops"], 4
        ),
        "deep_minus_shallow_target_loops": round(
            deep_s["mean_target_loops"] - shallow_s["mean_target_loops"], 4
        ),
        "by_task": {
            task: _aggregate_reasoning_slice(
                rows, cfg, variant, arch=m_arch, n_kv_heads=m_kv
            )
            for task, rows in sorted(by_task.items())
        },
    }


def evaluate_orbit_memory_on_reasoning(
    *,
    ckpt_path: Path,
    tokenizer_path: Path,
    variant: str | None = None,
    d_model: int | None = None,
    d_ff: int | None = None,
    n_layers: int | None = None,
    n_heads: int | None = None,
    loop_count: int | None = None,
    max_seq: int | None = None,
    mem_len: int = 24,
    max_new_tokens: int = 12,
    n_shallow: int = 100,
    n_deep: int = 100,
    reasoning_seed: int = 20260701,
    retrieval_gate: bool = True,
    bf16: bool = False,
    fp16: bool = False,
) -> dict[str, Any]:
    """Run disjoint shallow-vs-deep reasoning eval on a saved Orbit-Memory checkpoint."""
    model, bpe, cfg, eff_variant, ckpt_step, device, device_name = (
        load_orbit_memory_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            variant=variant,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            n_heads=n_heads,
            loop_count=loop_count,
            max_seq=max_seq,
            bf16=bf16,
            fp16=fp16,
        )
    )
    res = score_loaded_model_on_reasoning_suite(
        model=model,
        tokenizer=bpe,
        cfg=cfg,
        variant=eff_variant,
        device=device,
        mem_len=mem_len,
        max_new_tokens=max_new_tokens,
        n_shallow=n_shallow,
        n_deep=n_deep,
        reasoning_seed=reasoning_seed,
        retrieval_gate=retrieval_gate,
        bf16=bf16,
        fp16=fp16,
    )
    return {
        "step": "orbit_memory_reasoning_eval",
        "git_commit": _git_rev(REPO_ROOT),
        "variant": eff_variant,
        "device": device,
        "device_name": device_name,
        "inputs": {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "ckpt_step": ckpt_step,
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha256": _sha256_file(tokenizer_path),
        },
        **res,
    }


def generate_orbit_memory_reply(
    *,
    model: Any,
    tokenizer: Any,
    cfg: OrbitConfig,
    mem_index: FastMemoryIndex,
    prompt: str,
    device: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    retrieval_gate: bool = False,
    bf16: bool = False,
    fp16: bool = False,
) -> dict[str, Any]:
    """Generate one grounded reply with BM25 lookup and report loop/memory stats."""
    import torch

    prompt_clean = prompt.rstrip()
    if not prompt_clean:
        raise ValueError("Prompt must be non-empty")
    prompt_ids = [int(i) for i in tokenizer.encode(prompt_clean).ids]
    if not prompt_ids:
        raise ValueError("Tokenizer produced empty prompt IDs")
    if len(prompt_ids) >= cfg.max_seq:
        prompt_ids = prompt_ids[-(cfg.max_seq - 1) :]

    chunk, mem_ids = mem_index.lookup([prompt_clean], confidence_gate=retrieval_gate)[0]
    mem_t = torch.tensor([mem_ids], device=device, dtype=torch.long)

    autocast_ctx = _autocast_ctx(bf16=bf16, fp16=fp16, device=device)

    gen_ids: list[int] = []
    loops_trace: list[float] = []
    mem_trace: list[float] = []
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    steps_left = min(max_new_tokens, cfg.max_seq - len(prompt_ids))

    with torch.inference_mode(), autocast_ctx:
        for _ in range(steps_left):
            logits, stats = model(cur, mem_idx=mem_t)
            loops_trace.append(float(stats["eval_executed_loops"]))
            mem_trace.append(float(stats["eval_mem_rate"]))
            next_logits = logits[0, -1].float()
            if temperature > 0.0:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_tok = int(torch.argmax(next_logits).item())
            gen_ids.append(next_tok)
            cur = torch.cat(
                [cur, torch.tensor([[next_tok]], device=device, dtype=torch.long)],
                dim=1,
            )
            if "\n" in tokenizer.decode(gen_ids):
                break

    answer = tokenizer.decode(gen_ids).split("\n", 1)[0].strip()
    return {
        "answer": answer,
        "generated_tokens": len(gen_ids),
        "executed_loops": round(sum(loops_trace) / max(len(loops_trace), 1), 4),
        "mem_read_rate": round(sum(mem_trace) / max(len(mem_trace), 1), 4),
        "retrieved_chunk_id": chunk.chunk_id,
        "retrieved_source": chunk.source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("probes", "rag_stress", "reasoning", "ask", "chat"),
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--variant", default=None, choices=VARIANTS)
    parser.add_argument("--probes", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--include-synthetic-facts", action="store_true")
    parser.add_argument("--fact-seed", type=int, default=20260102 + 100)
    parser.add_argument("--n-seen-facts", type=int, default=20000)
    parser.add_argument("--n-unseen-facts", type=int, default=500)
    parser.add_argument("--n-matched", type=int, default=100)
    parser.add_argument("--n-paraphrase", type=int, default=100)
    parser.add_argument("--n-abstention", type=int, default=100)
    parser.add_argument("--rag-seed", type=int, default=20260301)
    parser.add_argument("--n-shallow", type=int, default=100)
    parser.add_argument("--n-deep", type=int, default=100)
    parser.add_argument("--reasoning-seed", type=int, default=20260701)
    parser.add_argument("--abstention-answer", default="Unknown")
    parser.add_argument("--retrieval-gate", action="store_true")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--loop-count", type=int, default=None)
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--mem-len", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-shallow-depth", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "probes":
        if args.probes is None:
            raise ValueError("--probes is required when --mode probes")
        out_path = args.out or (_private_dir() / "orbit_memory_probes" / "eval.json")
        assert_not_locked_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = evaluate_orbit_memory_on_probes(
            ckpt_path=args.ckpt,
            probes_path=args.probes,
            tokenizer_path=args.bpe_tokenizer,
            variant=args.variant,
            corpus_path=args.corpus,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            loop_count=args.loop_count,
            max_seq=args.max_seq,
            mem_len=args.mem_len,
            max_new_tokens=args.max_new_tokens,
            max_shallow_depth=args.max_shallow_depth,
            bf16=args.bf16,
            fp16=args.fp16,
            limit=args.limit,
        )
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_path}\n"
            + json.dumps(
                {
                    "variant": result["variant"],
                    "probes": result["config"]["probes_evaluated"],
                    "overall": result["metrics"]["overall"],
                    "telemetry": result["loop_telemetry"]["overall"],
                },
                indent=2,
            )
        )
        return

    if args.mode == "rag_stress":
        out_path = args.out or (
            _private_dir() / "orbit_memory_rag_stress" / "eval.json"
        )
        assert_not_locked_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = evaluate_orbit_memory_on_rag_stress(
            ckpt_path=args.ckpt,
            tokenizer_path=args.bpe_tokenizer,
            variant=args.variant,
            corpus_path=args.corpus,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            loop_count=args.loop_count,
            max_seq=args.max_seq,
            mem_len=args.mem_len,
            max_new_tokens=args.max_new_tokens,
            n_matched=args.n_matched,
            n_paraphrase=args.n_paraphrase,
            n_abstention=args.n_abstention,
            rag_seed=args.rag_seed,
            abstention_answer=args.abstention_answer,
            retrieval_gate=args.retrieval_gate,
            bf16=args.bf16,
            fp16=args.fp16,
            limit=args.limit,
        )
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_path}\n"
            + json.dumps(
                {
                    "variant": result["variant"],
                    "overall": result["overall"],
                    "by_slice": result["by_slice"],
                },
                indent=2,
            )
        )
        return

    if args.mode == "reasoning":
        out_path = args.out or (_private_dir() / "orbit_memory_reasoning" / "eval.json")
        assert_not_locked_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = evaluate_orbit_memory_on_reasoning(
            ckpt_path=args.ckpt,
            tokenizer_path=args.bpe_tokenizer,
            variant=args.variant,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            loop_count=args.loop_count,
            max_seq=args.max_seq,
            mem_len=args.mem_len,
            max_new_tokens=args.max_new_tokens,
            n_shallow=args.n_shallow,
            n_deep=args.n_deep,
            reasoning_seed=args.reasoning_seed,
            retrieval_gate=args.retrieval_gate,
            bf16=args.bf16,
            fp16=args.fp16,
        )
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_path}\n"
            + json.dumps(
                {
                    "variant": result["variant"],
                    "overall": result["overall"],
                    "shallow": result["shallow"],
                    "deep": result["deep"],
                    "deep_minus_shallow_loops": result["deep_minus_shallow_loops"],
                    "deep_minus_shallow_target_loops": result[
                        "deep_minus_shallow_target_loops"
                    ],
                },
                indent=2,
            )
        )
        return

    model, bpe, cfg, eff_variant, ckpt_step, device, device_name = (
        load_orbit_memory_checkpoint(
            ckpt_path=args.ckpt,
            tokenizer_path=args.bpe_tokenizer,
            variant=args.variant,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            loop_count=args.loop_count,
            max_seq=args.max_seq,
            bf16=args.bf16,
            fp16=args.fp16,
        )
    )
    mem_index, bank_mode = _prepare_memory_index(
        tokenizer=bpe,
        mem_len=args.mem_len,
        corpus_path=args.corpus,
        include_synthetic_facts=args.include_synthetic_facts,
        fact_seed=args.fact_seed,
        n_seen_facts=args.n_seen_facts,
        n_unseen_facts=args.n_unseen_facts,
    )

    if args.mode == "ask":
        if not args.prompt:
            raise ValueError("--prompt is required when --mode ask")
        reply = generate_orbit_memory_reply(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            mem_index=mem_index,
            prompt=args.prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            retrieval_gate=args.retrieval_gate,
            bf16=args.bf16,
            fp16=args.fp16,
        )
        print(
            json.dumps(
                {"variant": eff_variant, "ckpt_step": ckpt_step, **reply}, indent=2
            )
        )
        return

    print(
        f"Loaded {eff_variant} (step={ckpt_step}, device={device_name}, bank={bank_mode}). "
        "Type 'exit' or 'quit' to stop."
    )
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text or user_text.lower() in {"exit", "quit"}:
            break
        reply = generate_orbit_memory_reply(
            model=model,
            tokenizer=bpe,
            cfg=cfg,
            mem_index=mem_index,
            prompt=user_text,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            retrieval_gate=args.retrieval_gate,
            bf16=args.bf16,
            fp16=args.fp16,
        )
        print(
            f"Orbit> {reply['answer']} "
            f"[loops={reply['executed_loops']}, mem={reply['mem_read_rate']}, "
            f"hit={reply['retrieved_chunk_id']} ({reply['retrieved_source']})]"
        )


if __name__ == "__main__":
    main()
