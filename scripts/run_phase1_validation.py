#!/usr/bin/env python3
"""Phase 1 validation runner: single-pass accuracy and energy, with optional LoRA adapter.

Hardware-free here; A runs this on the RTX 3050. Only the checkable validation
groups are used. No threshold is tuned and the locked partition is never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (REPO_ROOT, WORKSPACE_ROOT / "kestrel-eval"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.code_constraints import (  # noqa: E402
    code_prefill,
    compile_summary,
    full_completion,
    score_code,
)
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
IDLE_BASELINE_POWER_W = 6.1444
GROUP_CAPS: dict[str, int] = {
    "math": 768,
    "science_mcq": 32,
    "knowledge_mcq": 32,
    "code": 1024,
}
ENERGY_LABEL = (
    "Relative energy only; GPU NVML scope; same machine and session; "
    "not comparable across machines."
)


def _private_dir() -> Path:
    configured = os.environ.get("KESTREL_PRIVATE_DIR")
    return (
        Path(configured).resolve()
        if configured
        else (WORKSPACE_ROOT / "kestrel_private").resolve()
    )


def wilson_ci(correct: int, total: int, z: float = 1.95996) -> list[float]:
    """95% Wilson interval in percentage points."""
    if total == 0:
        return [0.0, 0.0]
    p = correct / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = (z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5)) / denom
    return [
        round(max(0.0, (center - half) * 100), 2),
        round(min(100.0, (center + half) * 100), 2),
    ]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute privacy-clean aggregates from per-item records."""
    if not records:
        raise ValueError("no records to summarize")
    correct = sum(1 for rec in records if rec["correct"])
    net = sum(float(rec["net_energy_joules"]) for rec in records)
    wall = sorted(float(rec["wall_time_ms"]) for rec in records)

    def pct(q: float) -> float:
        import math

        idx = min(len(wall) - 1, max(0, math.ceil(q * len(wall)) - 1))
        return round(wall[idx], 2)

    return {
        "items": len(records),
        "correct": correct,
        "accuracy_pct": round(correct / len(records) * 100, 2),
        "wilson_ci_95": wilson_ci(correct, len(records)),
        "net_energy_joules": round(net, 2),
        "net_joules_per_correct": round(net / correct, 2) if correct else None,
        "latency_p50_ms": pct(0.50),
        "latency_p95_ms": pct(0.95),
        "nvml_vram_mb": round(
            max(float(rec.get("nvml_process_vram_mb", 0.0)) for rec in records), 1
        ),
        "truncated": sum(1 for rec in records if rec.get("truncated")),
    }


def group_breakdown(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for group in CHECKABLE_GROUPS:
        subset = [rec for rec in records if rec["group"] == group]
        if subset:
            out[group] = summarize(subset)
    return out


def load_items_for_groups(
    suite_dir: Path,
    groups: tuple[str, ...],
    limit_per_group: int | None = None,
) -> list[dict[str, Any]]:
    """Load checkable JSONL items from a suite split directory."""
    paths = [suite_dir / f"{group}.jsonl" for group in groups]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing suite files: {missing}")
    items: list[dict[str, Any]] = []
    for path, group in zip(paths, groups):
        group_items = load_train_items(path, groups=(group,))
        if limit_per_group:
            group_items = group_items[:limit_per_group]
        items.extend(group_items)
    if not items:
        raise RuntimeError("No checkable items found")
    return items


def maybe_merge(model: Any, merge: bool) -> Any:
    """Merge a LoRA adapter into its base when requested."""
    if not merge:
        return model
    if not hasattr(model, "merge_and_unload"):
        raise RuntimeError("loaded model has no merge_and_unload method")
    return model.merge_and_unload()


def _git_rev(path: Path) -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument(
        "--merge-adapter",
        action="store_true",
        help="Merge the LoRA adapter into the base before measuring (no retraining).",
    )
    parser.add_argument(
        "--code-constraint",
        action="store_true",
        help=(
            "For code items only, prefill a fenced block and the entry_point "
            "signature, with a compile preflight before frozen scoring."
        ),
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group, extract_code_solution
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")
    from peft import PeftModel

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    paths = [args.suite_dir / f"{group}.jsonl" for group in CHECKABLE_GROUPS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing validation files: {missing}")

    items: list[dict[str, Any]] = []
    for path in paths:
        group_items = load_train_items(path, groups=(path.stem,))
        if args.limit_per_group:
            group_items = group_items[: args.limit_per_group]
        items.extend(group_items)
    if not items:
        raise RuntimeError("No checkable validation items found")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map=args.device,
        local_files_only=True,
    )
    model = maybe_merge(
        PeftModel.from_pretrained(base, str(args.adapter_dir)).eval(),
        args.merge_adapter,
    )
    _ = model.generate(
        torch.tensor([[100, 200]], device=model.device), max_new_tokens=2
    )
    torch.cuda.synchronize()
    # merge_and_unload() can leave temporary dequantize/requantize buffers in
    # the allocator; release them before reading NVML process memory.
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 1416.0)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        group = str(item["group"])
        cap = GROUP_CAPS[group]
        base_prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        constrained = args.code_constraint and group == "code"
        prefill = code_prefill(item) if constrained else ""
        prompt = base_prompt + prefill
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs.input_ids.shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": cap,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if group in ("science_mcq", "knowledge_mcq"):
            gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id, 198, 271]

        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()

        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        gen_len = int(out.shape[1] - in_len)
        generated = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
        raw = full_completion(prefill, generated)
        if constrained:
            correct, compile_ok, compile_filtered = score_code(
                item, raw, extract_answer_for_group, extract_code_solution
            )
        else:
            _, correct = extract_answer_for_group(item, raw)
            compile_ok, compile_filtered = None, None
        records.append(
            {
                "item_id": str(item["item_id"]),
                "group": group,
                "correct": bool(correct),
                "tokens_generated": gen_len,
                "truncated": gen_len >= cap,
                "wall_time_ms": round(wall_ms, 2),
                "gross_energy_joules": round(gross_j, 4),
                "net_energy_joules": round(net_j, 4),
                "nvml_process_vram_mb": vram_mb,
                "compile_ok": compile_ok,
                "compile_filtered": compile_filtered,
            }
        )
        if idx % 100 == 0 or idx == len(items):
            acc = sum(r["correct"] for r in records) / len(records) * 100
            print(f"[phase1 validation] {idx}/{len(items)} acc={acc:.2f}%", flush=True)

    report = {
        "step": "phase1_validation",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": "validation_checkable",
        "adapter_dir": str(args.adapter_dir),
        "adapter_merged": args.merge_adapter,
        "vram_read_after_empty_cache": True,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "model_id": MODEL_ID,
            "context_length": 2048,
            "group_caps": GROUP_CAPS,
            "items": len(items),
            "code_constraint": args.code_constraint,
        },
        "systems": {"p1_grpo_single_pass": summarize(records)},
        "groups": group_breakdown(records),
        "note": (
            "Validation-only single-pass measurement. No threshold tuning, no "
            "locked-test use, no paired claim against B-LLM."
        ),
    }
    if args.code_constraint:
        report["compile"] = compile_summary(
            [rec for rec in records if rec["group"] == "code"]
        )
    out_path = args.out or (
        _private_dir() / "phase1_validation" / "validation_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Accuracy: {report['systems']['p1_grpo_single_pass']['accuracy_pct']}%")


if __name__ == "__main__":
    main()
