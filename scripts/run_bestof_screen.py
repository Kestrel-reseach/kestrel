#!/usr/bin/env python3
"""Likelihood best-of-n + selective-answering screen on validation checkable.

Hardware-free here; A runs on the RTX 3050 with the adopted S1 GGUF. Arms:
greedy (T=0) vs best-of-4 samples (T=0.7) ranked by mean completion logprob.
Also records per-item sample agreement for the bestof arm so accuracy at
fixed coverage (selective answering) can be reported. No training.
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

from kestrel.bestof import (  # noqa: E402
    BESTOF_ARMS,
    agreement_rate,
    arm_summary,
    best_sample_index,
    bestof_verdict,
    paired_vs_greedy,
    selective_curve,
)
from kestrel.falcon_screen import strip_leading_bos  # noqa: E402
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
CONTEXT_LENGTH = 2048


def completion_logprobs(result: dict[str, Any]) -> list[float]:
    """Extract per-token logprobs across llama.cpp response shapes."""
    lp = result["choices"][0].get("logprobs") or {}
    values: list[float] = []
    flat = lp.get("token_logprobs")
    if isinstance(flat, list):
        values.extend(float(x) for x in flat if x is not None)
    if not values:
        for entry in lp.get("content", []) or []:
            if not isinstance(entry, dict):
                continue
            if entry.get("logprob") is not None:
                values.append(float(entry["logprob"]))
            for tok in entry.get("token_logprob", []) or []:
                values.append(float(tok))
    return values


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

    mcq = ("science_mcq", "knowledge_mcq")
    warmup_left = {arm: args.warmup_per_arm for arm in BESTOF_ARMS}
    records: list[dict[str, Any]] = []
    agreements: list[dict[str, Any]] = []
    logprob_samples = 0
    bestof_samples_total = 0
    for step, (item_index, arm_index) in enumerate(
        interleave_items(len(items), len(BESTOF_ARMS), args.seed), 1
    ):
        arm = BESTOF_ARMS[arm_index]
        item = items[item_index]
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prompt = strip_leading_bos(prompt, getattr(tokenizer, "bos_token", None))

        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        tokens = 0
        if arm == "greedy":
            result = llm.create_completion(
                prompt=prompt,
                max_tokens=GROUP_CAPS[group],
                temperature=0.0,
                stop=["\n"] if group in mcq else None,
            )
            tokens = int(result.get("usage", {}).get("completion_tokens", 0))
            generated = str(result["choices"][0]["text"]).strip()
            _, correct = extract_answer_for_group(item, generated)
            agreement = 1.0
        else:
            samples: list[tuple[str, list[float]]] = []
            extracted_all: list[str] = []
            for _ in range(args.samples):
                result = llm.create_completion(
                    prompt=prompt,
                    max_tokens=GROUP_CAPS[group],
                    temperature=args.temperature,
                    stop=["\n"] if group in mcq else None,
                    logprobs=True,
                )
                tokens += int(result.get("usage", {}).get("completion_tokens", 0))
                text = str(result["choices"][0]["text"])
                lps = completion_logprobs(result)
                bestof_samples_total += 1
                logprob_samples += 1 if lps else 0
                samples.append((text, lps))
                extracted_all.append(
                    str(extract_answer_for_group(item, text.strip())[0])
                )
            chosen_text, _chosen_lps = samples[best_sample_index(samples)]
            _, correct = extract_answer_for_group(item, chosen_text.strip())
            agreement = agreement_rate(extracted_all)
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
        if arm == "bestof":
            agreements.append({"correct": bool(correct), "agreement": agreement})
        if step % 400 == 0:
            print(f"[bestof screen] {step}/{len(items) * 2}", flush=True)

    if not agreements:
        raise RuntimeError("no best-of records collected (logprobs unavailable?)")
    paired = paired_vs_greedy(records, seed=args.seed)
    systems = arm_summary(records)
    greedy_jpc = systems["greedy"]["net_joules_per_correct"]
    bestof_jpc = systems["bestof"]["net_joules_per_correct"]
    ratio = round(bestof_jpc / greedy_jpc, 4) if greedy_jpc and bestof_jpc else None
    verdict = bestof_verdict(
        delta_pp=paired["delta_pp"], ci_pp=paired["ci_pp"], energy_ratio_value=ratio
    )
    report: dict[str, Any] = {
        "step": "bestof_selective_demo_screen",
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
            "logprob_samples": logprob_samples,
            "bestof_samples_total": bestof_samples_total,
        },
        "systems": systems,
        "paired": paired,
        "energy_ratio_vs_greedy": ratio,
        "selective_curve": selective_curve(agreements),
        "verdict": verdict,
        "note": (
            "Demo-oriented inference screen: likelihood best-of-4 vs greedy, "
            "plus agreement-based selective answering curve. Energy sums all "
            "samples for the best-of arm. Validation-level only."
        ),
    }
    out_path = args.out or (_private_dir() / "bestof_screen" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Bestof delta {paired['delta_pp']} pp, ratio {ratio}, "
        f"verdict {verdict['verdict']}"
    )


if __name__ == "__main__":
    main()
