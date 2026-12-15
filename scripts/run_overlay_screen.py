#!/usr/bin/env python3
"""Inference-overlay demo screen: greedy vs majority-vote@k on validation checkable.

Hardware-free here; A runs on the RTX 3050 with the adopted S1 GGUF. Arms are
interleaved per item: greedy (temperature 0) and majority (k samples at the
overlay temperature, frozen-extractor vote; code falls back to sample 0).
Energy for the majority arm sums all k samples. No training, no gate change.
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

from kestrel.falcon_screen import strip_leading_bos  # noqa: E402
from kestrel.overlay import (  # noqa: E402
    OVERLAY_ARMS,
    arm_summary,
    choose_sample,
    overlay_verdict,
    paired_overlay,
)
from kestrel.paired_eval import interleave_items  # noqa: E402
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    GROUP_CAPS,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
)

BASE_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
MCQ_GROUPS = ("science_mcq", "knowledge_mcq")
CONTEXT_LENGTH = 2048


def generate_samples(
    llm: Any, prompt: str, group: str, *, k: int, temperature: float
) -> tuple[list[str], int]:
    """Generate k sampled completions; returns texts and total completion tokens."""
    texts: list[str] = []
    total_tokens = 0
    for _ in range(k):
        result = llm.create_completion(
            prompt=prompt,
            max_tokens=GROUP_CAPS[group],
            temperature=temperature,
            stop=["\n"] if group in MCQ_GROUPS else None,
        )
        texts.append(str(result["choices"][0]["text"]))
        total_tokens += int(result.get("usage", {}).get("completion_tokens", 0))
    return texts, total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tokenizer-id", default=BASE_TOKENIZER)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--warmup-per-arm", type=int, default=10)
    parser.add_argument("--split-label", default="validation_checkable")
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

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)
    llm = Llama(
        model_path=str(args.gguf),
        n_ctx=CONTEXT_LENGTH,
        n_gpu_layers=-1,
        seed=args.seed,
        verbose=False,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    warmup_left = {arm: args.warmup_per_arm for arm in OVERLAY_ARMS}
    records: list[dict[str, Any]] = []
    for step, (item_index, arm_index) in enumerate(
        interleave_items(len(items), len(OVERLAY_ARMS), args.seed), 1
    ):
        arm = OVERLAY_ARMS[arm_index]
        item = items[item_index]
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prompt = strip_leading_bos(prompt, getattr(tokenizer, "bos_token", None))

        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        if arm == "greedy":
            samples, tokens = generate_samples(llm, prompt, group, k=1, temperature=0.0)
            chosen = samples[0]
            _, correct = extract_answer_for_group(item, chosen.strip())
        else:
            samples, tokens = generate_samples(
                llm, prompt, group, k=args.samples, temperature=args.temperature
            )
            chosen, _, correct = choose_sample(samples, item, extract_answer_for_group)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()
        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        if warmup_left[arm] > 0:
            warmup_left[arm] -= 1
            continue
        records.append(
            {
                "item_id": str(item["item_id"]),
                "group": group,
                "arm": arm,
                "correct": bool(correct),
                "tokens_generated": tokens,
                "wall_time_ms": round(wall_ms, 2),
                "net_energy_joules": round(net_j, 4),
            }
        )
        if step % 400 == 0:
            print(f"[overlay screen] {step}/{len(items) * 2}", flush=True)

    paired = paired_overlay(records, seed=args.seed)
    systems = arm_summary(records)
    greedy_jpc = systems["greedy"]["net_joules_per_correct"]
    majority_jpc = systems["majority"]["net_joules_per_correct"]
    ratio = round(majority_jpc / greedy_jpc, 4) if greedy_jpc and majority_jpc else None
    verdict = overlay_verdict(
        delta_pp=paired["delta_pp"], ci_pp=paired["ci_pp"], energy_ratio_value=ratio
    )
    by_group: dict[str, Any] = {}
    for group in CHECKABLE_GROUPS:
        rows = {
            arm: [r for r in records if r["arm"] == arm and r["group"] == group]
            for arm in OVERLAY_ARMS
        }
        if rows["greedy"] and rows["majority"]:
            by_group[group] = {
                arm: {
                    "correct": sum(1 for r in rows[arm] if r["correct"]),
                    "items": len(rows[arm]),
                }
                for arm in OVERLAY_ARMS
            }
    report: dict[str, Any] = {
        "step": "inference_overlay_demo_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "gguf": str(args.gguf),
            "tokenizer": args.tokenizer_id,
            "samples": args.samples,
            "temperature": args.temperature,
            "items": len(items),
            "group_caps": GROUP_CAPS,
            "context_length": CONTEXT_LENGTH,
        },
        "systems": systems,
        "per_group": by_group,
        "paired": paired,
        "energy_ratio_vs_greedy": ratio,
        "verdict": verdict,
        "vram": {"nvml_process_vram_mb": round(vram_mb, 1)},
        "note": (
            "Demo-oriented inference overlay screen. Majority voting trades "
            "k samples of energy for accuracy; reported honestly, gated only "
            "by the pre-registered demo-lift rule. Validation-level only."
        ),
    }
    out_path = args.out or (_private_dir() / "overlay_screen" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Overlay delta {paired['delta_pp']} pp, ratio {ratio}, "
        f"verdict {verdict['verdict']}"
    )


if __name__ == "__main__":
    main()
