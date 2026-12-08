#!/usr/bin/env python3
"""Paired evaluation harness for two LoRA arms in one process.

Both adapters share one 4-bit base model and are interleaved item by item, so
session drift cannot masquerade as a treatment effect. Hardware-free here; A
runs this on the RTX 3050. Validation only, frozen prompts/caps/extractor, no
threshold change, no locked or reserve data.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
# Insert the foreign root first so REPO_ROOT ends up at sys.path[0].
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.paired_eval import (  # noqa: E402
    interleave_items,
    paired_bootstrap_ci,
    paired_se_pp,
    summarize_arm,
)
from kestrel.phase1_rewards import load_train_items  # noqa: E402
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    GROUP_CAPS,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ARM_NAMES = ("a", "b")
ALL_CAPS = {
    **GROUP_CAPS,
    "knowledge_qa": 64,
    "memory_probe": 64,
}
MCQ_GROUPS = ("science_mcq", "knowledge_mcq")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-a", type=Path, required=True)
    parser.add_argument(
        "--adapter-b",
        type=Path,
        default=None,
        help="Omit to compare against the base model with all adapters disabled.",
    )
    parser.add_argument("--label-a", default="a")
    parser.add_argument("--label-b", default="b")
    parser.add_argument("--base-model-id", default=BASE_MODEL_ID)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--warmup-per-arm", type=int, default=20)
    parser.add_argument("--split-label", default="validation_checkable")
    parser.add_argument(
        "--groups",
        default="math,science_mcq,knowledge_mcq,code",
        help="Comma-separated group names to evaluate.",
    )
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model

    if not args.adapter_a.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_a}")
    if args.adapter_b is not None and not args.adapter_b.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_b}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    if not groups:
        raise ValueError("--groups must name at least one group")
    unknown = [g for g in groups if g not in ALL_CAPS]
    if unknown:
        raise ValueError(f"Unknown group(s): {unknown}")
    paths = [args.suite_dir / f"{group}.jsonl" for group in groups]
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

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        quantization_config=bnb_cfg,
        device_map=args.device,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        base, str(args.adapter_a), adapter_name=ARM_NAMES[0]
    )
    if args.adapter_b is not None:
        model.load_adapter(str(args.adapter_b), adapter_name=ARM_NAMES[1])
    model.eval()

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    labels = {ARM_NAMES[0]: args.label_a, ARM_NAMES[1]: args.label_b}
    warmup_left = {name: args.warmup_per_arm for name in ARM_NAMES}
    records: list[dict[str, Any]] = []
    pairs = interleave_items(len(items), len(ARM_NAMES), args.seed)
    for step, (item_index, arm_index) in enumerate(pairs, 1):
        arm = ARM_NAMES[arm_index]
        item = items[item_index]
        use_base = args.adapter_b is None and arm == ARM_NAMES[1]
        if not use_base:
            model.set_adapter(arm)
        context = model.disable_adapter() if use_base else nullcontext()
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = int(enc.input_ids.shape[1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": ALL_CAPS[group],
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if group in MCQ_GROUPS:
            gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id, 198, 271]

        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        with context, torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()

        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        generated = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
        _, correct = extract_answer_for_group(item, generated)
        gen_len = int(out.shape[1] - in_len)
        if warmup_left[arm] > 0:
            warmup_left[arm] -= 1
            continue
        records.append(
            {
                "item_id": str(item["item_id"]),
                "group": group,
                "arm": arm,
                "correct": bool(correct),
                "tokens_generated": gen_len,
                "truncated": gen_len >= ALL_CAPS[group],
                "wall_time_ms": round(wall_ms, 2),
                "net_energy_joules": round(net_j, 4),
            }
        )
        if step % 400 == 0:
            print(f"[paired eval] {step}/{len(pairs)}", flush=True)

    by_arm = {arm: [rec for rec in records if rec["arm"] == arm] for arm in ARM_NAMES}
    by_id_arm = {(rec["item_id"], rec["arm"]): rec for rec in records}
    correctness_diffs = [
        float(by_id_arm[(rec["item_id"], ARM_NAMES[0])]["correct"])
        - float(by_id_arm[(rec["item_id"], ARM_NAMES[1])]["correct"])
        for rec in by_arm[ARM_NAMES[0]]
        if (rec["item_id"], ARM_NAMES[1]) in by_id_arm
    ]
    ci = paired_bootstrap_ci(correctness_diffs, seed=args.seed)
    se_pp = paired_se_pp(correctness_diffs)
    report = {
        "step": "delta_opd_paired_eval",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "warmup_per_arm": args.warmup_per_arm,
        "config": {
            "base_model_id": args.base_model_id,
            "adapter_a": str(args.adapter_a),
            "adapter_b": str(args.adapter_b) if args.adapter_b else None,
            "items": len(items),
            "group_caps": {group: ALL_CAPS[group] for group in groups},
            "context_length": 2048,
        },
        "systems": {labels[arm]: summarize_arm(by_arm[arm]) for arm in ARM_NAMES},
        "paired": {
            "correctness_delta_pp": round(
                sum(correctness_diffs) / len(correctness_diffs) * 100, 2
            ),
            "bootstrap_ci_pp": list(ci),
            "standard_error_pp": se_pp,
            "mde_80pct_pp": round(2.8 * se_pp, 2),
        },
        "vram": {"nvml_process_vram_mb": round(vram_mb, 1)},
        "note": (
            "Validation-only paired evaluation. No threshold tuning, no locked "
            "or reserve data, no product claim. Relative energy only."
        ),
    }
    out_path = args.out or (_private_dir() / "delta_opd" / "paired_validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Paired delta: {report['paired']['correctness_delta_pp']} pp")


if __name__ == "__main__":
    main()
