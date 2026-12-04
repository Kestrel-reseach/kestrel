#!/usr/bin/env python3
"""V2 rank-1 screen: a candidate base model on the frozen checkable validation.

Hardware-free here; A runs this on the RTX 3050. No adapter, no training, no
threshold tuning and no locked-test access. Prompt formatting, group caps,
answer extraction and energy accounting are the same as the frozen Phase 1
single-pass runner, so the result can be read beside those numbers.

Two load paths:
  --model-id    a 4-bit NF4 transformers load (same quantisation as B-LLM)
  --gguf-path   a GGUF Q4_K_M load through llama.cpp, with --tokenizer-id
                giving the matching HF tokenizer used for prompt formatting
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
# Keep this repo first: kestrel-eval also has a scripts/ package. Insert the
# foreign root first so REPO_ROOT ends up at sys.path[0].
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    GROUP_CAPS,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
    group_breakdown,
    load_items_for_groups,
    summarize,
)

MCQ_GROUPS = ("science_mcq", "knowledge_mcq")
CONTEXT_LENGTH = 2048
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"


def resolve_sources(args: argparse.Namespace) -> tuple[str, str, str]:
    """Return (tokenizer_id, quantisation label, model label) without importing torch."""
    if args.gguf_path:
        if not args.tokenizer_id:
            raise ValueError("--tokenizer-id is required with --gguf-path")
        gguf = Path(args.gguf_path)
        if not gguf.is_file():
            raise FileNotFoundError(f"GGUF file not found: {gguf}")
        return args.tokenizer_id, "gguf", gguf.name
    if not args.model_id:
        raise ValueError("--model-id is required without --gguf-path")
    return args.model_id, "nf4", args.model_id


def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")[:80] or "candidate"


def stop_tokens(group: str, backend: str) -> list[str] | None:
    """Newline stop for MCQ, matching the frozen runner's newline EOS tokens."""
    if group not in MCQ_GROUPS:
        return None
    return ["\n"] if backend == "gguf" else [198, 271]


def build_report(
    *,
    records: list[dict[str, Any]],
    tokenizer_id: str,
    quantisation: str,
    model_label: str,
    args: argparse.Namespace,
    vram_mb: float,
) -> dict[str, Any]:
    """Privacy-clean aggregate report; no item text or raw outputs."""
    return {
        "step": "v2_base_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": getattr(args, "split_label", "validation_checkable"),
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "model_label": model_label,
            "tokenizer_id": tokenizer_id,
            "quantisation": quantisation,
            "context_length": CONTEXT_LENGTH,
            "group_caps": GROUP_CAPS,
            "items": len(records),
            "adapter": None,
            "code_constraint": False,
        },
        "systems": {"candidate": summarize(records)},
        "groups": group_breakdown(records),
        "vram": {
            "nvml_process_vram_mb": round(vram_mb, 1),
            "cap_mb": 1536,
            "within_cap": vram_mb <= 1536,
        },
        "note": (
            "Validation-only base-model screen. No adapter, no threshold "
            "tuning, no locked-test use, no paired claim against B-LLM. "
            "Relative energy only; compare within one session."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--tokenizer-id",
        default=None,
        help="HF tokenizer repo, required for --gguf-path (defaults to --model-id otherwise).",
    )
    parser.add_argument("--gguf-path", type=Path, default=None)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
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
        "--split-label",
        default="validation_checkable",
        help="Label written into the report; use reserve_checkable for the reserve set.",
    )
    args = parser.parse_args()

    tokenizer_id, quantisation, model_label = resolve_sources(args)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    items = load_items_for_groups(
        args.suite_dir,
        ("math", "science_mcq", "knowledge_mcq", "code"),
        args.limit_per_group,
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)

    generate: Callable[[str, str, int], tuple[str, int]]
    if args.gguf_path:
        from llama_cpp import Llama

        llm = Llama(
            model_path=str(args.gguf_path),
            n_ctx=CONTEXT_LENGTH,
            n_gpu_layers=args.n_gpu_layers,
            seed=args.seed,
            verbose=False,
        )

        def generate(prompt: str, group: str, cap: int) -> tuple[str, int]:
            result = llm.create_completion(
                prompt=prompt,
                max_tokens=cap,
                temperature=0.0,
                stop=stop_tokens(group, "gguf"),
            )
            text = str(result["choices"][0]["text"])
            tokens = int(result.get("usage", {}).get("completion_tokens", 0))
            return text, tokens

        # Warm up the runtime before the VRAM read.
        generate("test", "math", 2)
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            device_map=args.device,
            local_files_only=True,
        ).eval()

        def generate(prompt: str, group: str, cap: int) -> tuple[str, int]:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            in_len = int(inputs.input_ids.shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": cap,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id,
            }
            eos = stop_tokens(group, "nf4")
            if eos:
                gen_kwargs["eos_token_id"] = eos + [tokenizer.eos_token_id]
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            text = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
            return text, int(out.shape[1] - in_len)

        # Warm up the runtime before the VRAM read.
        generate("test", "math", 2)

    torch.cuda.synchronize()
    # Drop allocator staging buffers before reading NVML process memory.
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        group = str(item["group"])
        cap = GROUP_CAPS[group]
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        generated, gen_len = generate(prompt, group, cap)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()

        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        raw = generated.strip() if quantisation == "gguf" else generated
        _, correct = extract_answer_for_group(item, raw)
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
            }
        )
        if idx % 100 == 0 or idx == len(items):
            acc = sum(r["correct"] for r in records) / len(records) * 100
            print(f"[v2 base screen] {idx}/{len(items)} acc={acc:.2f}%", flush=True)

    report = build_report(
        records=records,
        tokenizer_id=tokenizer_id,
        quantisation=quantisation,
        model_label=model_label,
        args=args,
        vram_mb=vram_mb,
    )
    out_path = args.out or (
        _private_dir() / "v2_base_screen" / f"{slug(model_label)}_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Accuracy: {report['systems']['candidate']['accuracy_pct']}%")
    print(f"VRAM: {report['vram']['nvml_process_vram_mb']} MB")


if __name__ == "__main__":
    main()
