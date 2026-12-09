#!/usr/bin/env python3
"""Falcon-H1 A/B/A paired screen on the checkable validation or a fresh partition.

Hardware-free here; A runs on the RTX 3050. Arms 0 and 2 are the incumbent
GGUF runtime, arm 1 is Falcon-H1 GGUF. No training, no threshold/gate change,
no locked or consumed reserve data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.falcon_screen import (  # noqa: E402
    ARM_NAMES,
    arm_summary,
    curve_prompt_token_cap,
    drift_check,
    interleave_aba,
    paired_vs_baseline,
    strip_leading_bos,
)
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    GROUP_CAPS,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
)

BASE_GGUF = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
CANDIDATE_GGUF = "Falcon-H1-1.5B-Instruct-Q4_K_M.gguf"
BASE_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
CANDIDATE_TOKENIZER = "tiiuae/Falcon-H1-1.5B-Instruct"
MCQ_GROUPS = ("science_mcq", "knowledge_mcq")
CONTEXT_LENGTH = 2048


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-gguf", type=Path, required=True)
    parser.add_argument("--candidate-gguf", type=Path, required=True)
    parser.add_argument("--baseline-tokenizer-id", default=BASE_TOKENIZER)
    parser.add_argument("--candidate-tokenizer-id", default=CANDIDATE_TOKENIZER)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--warmup-per-arm", type=int, default=20)
    parser.add_argument("--split-label", default="validation_checkable")
    parser.add_argument("--mechanism", action="store_true")
    args = parser.parse_args()

    import torch
    from llama_cpp import Llama
    from transformers import AutoTokenizer

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model

    torch.manual_seed(args.seed)

    paths = [args.suite_dir / f"{group}.jsonl" for group in CHECKABLE_GROUPS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing suite files: {missing}")
    items: list[dict[str, Any]] = []
    for path in paths:
        group_items = load_train_items(path, groups=(path.stem,))
        if args.limit_per_group:
            group_items = group_items[: args.limit_per_group]
        items.extend(group_items)
    if not items:
        raise RuntimeError("No checkable items found")

    base_tok = AutoTokenizer.from_pretrained(
        args.baseline_tokenizer_id, local_files_only=True
    )
    cand_tok = AutoTokenizer.from_pretrained(
        args.candidate_tokenizer_id, local_files_only=True
    )
    backends = {
        0: (
            Llama(
                model_path=str(args.baseline_gguf),
                n_ctx=CONTEXT_LENGTH,
                n_gpu_layers=-1,
                seed=args.seed,
                verbose=False,
            ),
            base_tok,
        ),
        1: (
            Llama(
                model_path=str(args.candidate_gguf),
                n_ctx=CONTEXT_LENGTH,
                n_gpu_layers=-1,
                seed=args.seed,
                verbose=False,
            ),
            cand_tok,
        ),
    }
    backends[2] = backends[0]

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    warmup_left = {arm: args.warmup_per_arm for arm in ARM_NAMES}
    records: list[dict[str, Any]] = []
    for step, (item_index, arm_index) in enumerate(
        interleave_aba(len(items), args.seed), 1
    ):
        arm = ARM_NAMES[arm_index]
        llm, tokenizer = backends[arm_index]
        item = items[item_index]
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prompt = strip_leading_bos(prompt, getattr(tokenizer, "bos_token", None))
        gen_kwargs: dict[str, Any] = {
            "max_tokens": GROUP_CAPS[group],
            "temperature": 0.0,
            "stop": ["\n"] if group in MCQ_GROUPS else None,
        }
        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        result = llm.create_completion(prompt=prompt, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()
        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        generated = str(result["choices"][0]["text"])
        tokens = int(result.get("usage", {}).get("completion_tokens", 0))
        if warmup_left[arm] > 0:
            warmup_left[arm] -= 1
            continue
        _, correct = extract_answer_for_group(item, generated.strip())
        records.append(
            {
                "item_id": str(item["item_id"]),
                "group": group,
                "arm": arm,
                "correct": bool(correct),
                "tokens_generated": tokens,
                "truncated": tokens >= GROUP_CAPS[group],
                "wall_time_ms": round(wall_ms, 2),
                "net_energy_joules": round(net_j, 4),
            }
        )
        if step % 600 == 0:
            print(f"[falcon screen] {step}/{len(items) * 3}", flush=True)

    paired = paired_vs_baseline(records, seed=args.seed)
    drift = drift_check(records, seed=args.seed)
    report: dict[str, Any] = {
        "step": "falcon_h1_aba_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "warmup_per_arm": args.warmup_per_arm,
        "config": {
            "baseline_gguf": str(args.baseline_gguf),
            "candidate_gguf": str(args.candidate_gguf),
            "baseline_tokenizer": args.baseline_tokenizer_id,
            "candidate_tokenizer": args.candidate_tokenizer_id,
            "items": len(items),
            "group_caps": GROUP_CAPS,
            "context_length": CONTEXT_LENGTH,
        },
        "systems": arm_summary(records),
        "paired": paired,
        "drift": drift,
        "vram": {"nvml_process_vram_mb": round(vram_mb, 1)},
        "note": (
            "Validation-level paired screen with A/B/A bracketing. No "
            "threshold/gate change, no locked or consumed reserve data, no "
            "product claim. Relative energy only."
        ),
    }
    if args.mechanism:
        report["mechanism"] = measure_curves(backends, base_tok, cand_tok)
    out_path = args.out or (_private_dir() / "falcon_screen" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Paired delta: {paired['delta_pp']} pp, MDE {paired['mde_80pct_pp']} pp")


def measure_curves(
    backends: dict[int, Any], base_tok: Any, cand_tok: Any
) -> dict[str, Any]:
    """Approximate prefill time at 512/1024/2048 tokens via one-token completions."""
    out: dict[str, Any] = {}
    for name, arm, tokenizer in (
        ("baseline", 0, base_tok),
        ("candidate", 1, cand_tok),
    ):
        llm, _ = backends[arm]
        row: dict[str, Any] = {}
        for length in (512, 1024, 2048):
            cap = curve_prompt_token_cap(length, CONTEXT_LENGTH)
            prompt = "The capital of France is Paris. " * (length // 6 + 2)
            ids = tokenizer(
                prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids[0][:cap]
            trimmed = tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            t0 = time.perf_counter()
            llm.create_completion(prompt=trimmed, max_tokens=1, temperature=0.0)
            row[str(length)] = round((time.perf_counter() - t0) * 1000.0, 2)
        out[name] = row
    return out


if __name__ == "__main__":
    main()
