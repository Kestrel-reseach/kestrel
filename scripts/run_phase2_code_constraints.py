#!/usr/bin/env python3
"""Phase 2 experiment: baseline vs syntax/signature-constrained code generation.

Hardware-free here; A runs it on the RTX 3050. Only the validation code group is
used. Correctness still comes from the frozen extractor; the compile preflight
only skips the sandbox for candidates that cannot parse under the sandbox's own
prompt-prefix rule. No threshold, gate, seed, prompt default or locked data
change.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
# Keep this repo first: kestrel-eval also has a scripts/ package.
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.run_phase1_early_exit import paired_summary  # noqa: E402
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    GROUP_CAPS,
    IDLE_BASELINE_POWER_W,
    MODEL_ID,
    _git_rev,
    _private_dir,
    load_items_for_groups,
    maybe_merge,
    summarize,
)

ExtractFn = Callable[[dict[str, Any], str], tuple[Any, bool]]
CodeExtractFn = Callable[[str, str | None], str]
CODE_CAP = GROUP_CAPS["code"]


def entry_point(item: dict[str, Any]) -> str | None:
    metadata = item.get("metadata") or {}
    value = metadata.get("entry_point") or item.get("entry_point")
    return str(value) if value else None


def code_prefill(item: dict[str, Any]) -> str:
    """Start the assistant turn with a fenced block and the required function name.

    Synthetic code items already carry a ``def`` stub in the user prompt, so
    only the fence is added there to avoid duplicating the signature.
    """
    prompt = str(item.get("prompt", ""))
    ep = entry_point(item)
    if "def " in prompt:
        return "```python\n"
    if ep:
        return f"```python\ndef {ep}("
    return "```python\n"


def full_completion(prefill: str, generated: str) -> str:
    """Restore the forced prefill before scoring the generated continuation."""
    return f"{prefill}{generated}".strip()


def compile_preflight(
    item: dict[str, Any],
    raw: str,
    extract_code: CodeExtractFn,
) -> tuple[str, bool]:
    """Mirror the sandbox's code assembly and return (code_to_run, parses)."""
    code = extract_code(raw, entry_point(item))
    prompt = str(item.get("prompt", ""))
    ep = entry_point(item)
    has_def = (f"def {ep}" in code) if ep else ("def " in code)
    if prompt and not has_def and "def " in prompt:
        lines = code.splitlines()
        first_non_empty = next((line for line in lines if line.strip()), "")
        if first_non_empty and first_non_empty.startswith((" ", "\t")):
            code_to_run = f"{prompt.rstrip()}\n{code}"
        else:
            indented = "\n".join(
                ("    " + line if line.strip() else line) for line in lines
            )
            code_to_run = f"{prompt.rstrip()}\n{indented}"
    else:
        code_to_run = code
    try:
        ast.parse(code_to_run)
        return code_to_run, True
    except Exception:  # noqa: BLE001 - matches the sandbox's SyntaxError guard
        return code_to_run, False


def score_code(
    item: dict[str, Any],
    raw: str,
    extract_answer: ExtractFn,
    extract_code: CodeExtractFn,
) -> tuple[bool, bool, bool]:
    """Return (correct, compile_ok, compile_filtered) without changing scoring."""
    _, compile_ok = compile_preflight(item, raw, extract_code)
    if not compile_ok:
        # The sandbox would reject this before running any test, so skipping it
        # preserves the frozen correctness decision.
        return False, False, True
    _, correct = extract_answer(item, raw)
    return bool(correct), True, False


def compile_summary(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "compile_ok": sum(1 for rec in records if rec["compile_ok"]),
        "compile_filtered": sum(1 for rec in records if rec["compile_filtered"]),
    }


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
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--merge-adapter",
        action="store_true",
        help="Merge the LoRA adapter into the base before measuring (no retraining).",
    )
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group, extract_code_solution
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    items = load_items_for_groups(args.suite_dir, ("code",), args.limit)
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
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    def generate(prompt: str, prefill: str = "") -> tuple[str, int, float, float]:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = int(inputs.input_ids.shape[1])
        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=CODE_CAP,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gross_j = max(0.0, (read_gpu_energy_mj() - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        generated = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
        return (
            full_completion(prefill, generated),
            int(out.shape[1] - in_len),
            wall_ms,
            net_j,
        )

    baseline_records: list[dict[str, Any]] = []
    constrained_records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        base_prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prefill = code_prefill(item)
        for records, prompt, forced in (
            (baseline_records, base_prompt, ""),
            (constrained_records, base_prompt + prefill, prefill),
        ):
            raw, tokens, wall_ms, net_j = generate(prompt, forced)
            correct, compile_ok, filtered = score_code(
                item, raw, extract_answer_for_group, extract_code_solution
            )
            records.append(
                {
                    "item_id": str(item["item_id"]),
                    "group": "code",
                    "correct": correct,
                    "tokens_generated": tokens,
                    "truncated": tokens >= CODE_CAP,
                    "wall_time_ms": round(wall_ms, 2),
                    "net_energy_joules": round(net_j, 4),
                    "nvml_process_vram_mb": vram_mb,
                    "compile_ok": compile_ok,
                    "compile_filtered": filtered,
                }
            )
        if idx % 10 == 0 or idx == len(items):
            print(f"[phase2 code] {idx}/{len(items)}", flush=True)

    paired = paired_summary(baseline_records, constrained_records)
    paired["constrained"] = paired.pop("gated")
    report = {
        "step": "phase2_code_constraints",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": "validation_code_only",
        "adapter_dir": str(args.adapter_dir),
        "adapter_merged": args.merge_adapter,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "model_id": MODEL_ID,
            "context_length": 2048,
            "code_cap": CODE_CAP,
            "items": len(items),
            "constraint": (
                "Assistant prefill starts a fenced Python block and, when the user "
                "prompt has no def stub, the metadata entry_point signature. Compile "
                "preflight mirrors the sandbox prompt-prefix rule before frozen scoring."
            ),
        },
        "systems": {
            "baseline": summarize(baseline_records),
            "constrained": summarize(constrained_records),
        },
        "compile": {
            "baseline": compile_summary(baseline_records),
            "constrained": compile_summary(constrained_records),
        },
        "paired": paired,
        "note": (
            "Validation-only, code-group-only experiment. No threshold tuning, no "
            "locked-test use, no gate change, no claim against B-LLM."
        ),
    }
    out_path = args.out or (
        _private_dir() / "phase2_code_constraints" / "code_constraints_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Baseline: {report['systems']['baseline']['accuracy_pct']}%")
    print(f"Constrained: {report['systems']['constrained']['accuracy_pct']}%")


if __name__ == "__main__":
    main()
