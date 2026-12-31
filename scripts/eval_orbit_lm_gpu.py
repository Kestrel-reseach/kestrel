#!/usr/bin/env python3
"""Evaluate pure-LM GPU checkpoints (B1_modern / Orbit_fixed_L*) saved by train_orbit_lm_gpu.py.

Modes:
  - domains: sequential non-wrapping held-out cross-entropy & perplexity per --heldout NAME=PATH
  - reasoning: disjoint synthetic reasoning suite (n=200 default, PR #151 strict extractor)
  - probes: eval-only Suite v3 depth probes (depths 2..12; locked splits rejected)
  - ask: single-prompt greedy or sampled text generation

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
import time
from collections import defaultdict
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
    build_modern_lm_model,
    count_expected_params,
    estimate_flops_per_token,
    sha256_file,
)
from kestrel.orbit_memory import build_reasoning_eval_suite  # noqa: E402
from kestrel.orbit_probes import (  # noqa: E402
    aggregate_probe_metrics,
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
)
from scripts.run_phase1_validation import wilson_ci  # noqa: E402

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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=("domains", "reasoning", "probes", "ask")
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
    parser.add_argument("--max-shallow-depth", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-shallow", type=int, default=100)
    parser.add_argument("--n-deep", type=int, default=100)
    parser.add_argument("--reasoning-seed", type=int, default=20260701)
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
