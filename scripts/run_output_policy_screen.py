#!/usr/bin/env python3
"""Output-policy (brevity) A/B/A paired screen on the checkable validation slice.

Hardware-free here; A runs on the RTX 3050. Arms 0 and 2 use the frozen prompt,
arm 1 keeps the same weights and item text but appends a brevity instruction,
stops at the first line and caps generation per group. No training, no gate or
threshold change, no locked or consumed reserve data.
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
from kestrel.output_policy import (  # noqa: E402
    POLICY_ARMS,
    apply_brevity,
    arm_summary,
    drift_check,
    energy_ratio,
    interleave_policy_aba,
    paired_vs_baseline,
    policy_cap,
    policy_stop,
    screen_verdict,
    truncations_by_group,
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
BASE_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
CONTEXT_LENGTH = 2048


def brevity_prompt(item: dict[str, Any], tokenizer: Any) -> str:
    """Format the frozen item prompt with the brevity instruction in the system turn."""
    from evaluation.prompts import (
        build_chat_messages,
        get_assistant_prefill,
    )

    messages = build_chat_messages(item)
    messages = [dict(message) for message in messages]
    messages[0]["content"] = apply_brevity(messages[0]["content"])
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prefill = get_assistant_prefill(str(item.get("group", "")))
    return prompt + (prefill or "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tokenizer-id", default=BASE_TOKENIZER)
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

    warmup_left = {arm: args.warmup_per_arm for arm in POLICY_ARMS}
    records: list[dict[str, Any]] = []
    for step, (item_index, arm_index) in enumerate(
        interleave_policy_aba(len(items), args.seed), 1
    ):
        arm = POLICY_ARMS[arm_index]
        brevity = arm == "brevity"
        item = items[item_index]
        group = str(item["group"])
        if brevity:
            prompt = brevity_prompt(item, tokenizer)
        else:
            prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prompt = strip_leading_bos(prompt, getattr(tokenizer, "bos_token", None))
        cap = policy_cap(group, GROUP_CAPS[group], brevity=brevity)
        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        result = llm.create_completion(
            prompt=prompt,
            max_tokens=cap,
            temperature=0.0,
            stop=policy_stop(group, brevity=brevity),
        )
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
                "truncated": tokens >= cap,
                "wall_time_ms": round(wall_ms, 2),
                "net_energy_joules": round(net_j, 4),
            }
        )
        if step % 600 == 0:
            print(f"[output policy] {step}/{len(items) * 3}", flush=True)

    paired = paired_vs_baseline(records, seed=args.seed)
    drift = drift_check(records, seed=args.seed)
    ratios = energy_ratio(records)
    truncation = truncations_by_group(records)
    baseline_trunc = max(
        sum(truncation["baseline_a"].values()), sum(truncation["baseline_b"].values())
    )
    brevity_trunc = sum(truncation["brevity"].values())
    verdict = screen_verdict(
        delta_pp=paired["delta_pp"],
        ci_pp=paired["ci_pp"],
        energy_ratio_value=ratios,
        drift_pp=drift["drift_pp"],
        truncation_increase=max(0, brevity_trunc - baseline_trunc),
    )
    report: dict[str, Any] = {
        "step": "output_policy_aba_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "warmup_per_arm": args.warmup_per_arm,
        "config": {
            "gguf": str(args.gguf),
            "tokenizer": args.tokenizer_id,
            "items": len(items),
            "group_caps": GROUP_CAPS,
            "context_length": CONTEXT_LENGTH,
        },
        "systems": arm_summary(records),
        "paired": paired,
        "drift": drift,
        "energy_ratio_vs_baseline": ratios,
        "truncations_by_arm_group": truncation,
        "verdict": verdict,
        "vram": {"nvml_process_vram_mb": round(vram_mb, 1)},
        "note": (
            "Validation-level paired screen with A/B/A bracketing. Brevity is a "
            "generation policy: item text, scorer and weights are unchanged. "
            "No threshold/gate change, no locked or consumed reserve data, no "
            "product claim. Relative energy only."
        ),
    }
    out_path = args.out or (_private_dir() / "output_policy" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Paired delta: {paired['delta_pp']} pp, energy ratio "
        f"{ratios}, verdict {verdict['verdict']}"
    )


if __name__ == "__main__":
    main()
