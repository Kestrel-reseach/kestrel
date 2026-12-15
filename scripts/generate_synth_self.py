#!/usr/bin/env python3
"""Generate aligner completions for train items and rejection-sample them.

Hardware-free here; A runs this on a free T4. A same-family open-weight
aligner (default Qwen2.5-7B-Instruct, tokenizer-identical to the student)
samples k completions per checkable train item; the frozen extractor scores
each one. Raw generations and the filtered keep-set stay in the private dir.
No validation or locked data is read.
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

from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from kestrel.synth_self import select_synthetic, selection_stats  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_phase1_grpo import sha256_file  # noqa: E402

ALIGNER_ID = "Qwen/Qwen2.5-7B-Instruct"
CONTEXT_LENGTH = 2048
MAX_NEW_TOKENS = 512


def score_records(
    items: list[dict[str, Any]],
    generations: list[list[str]],
    extractor: Any,
) -> list[dict[str, Any]]:
    """Attach frozen-extractor correctness to each generated completion."""
    records: list[dict[str, Any]] = []
    for item, completions in zip(items, generations, strict=True):
        for completion in completions:
            _, correct = extractor(item, completion)
            records.append(
                {
                    "item_id": str(item["item_id"]),
                    "group": str(item.get("group", "")),
                    "completion": completion,
                    "correct": bool(correct),
                }
            )
    return records


def chunk_generations(
    decoded: list[str], batch_len: int, samples_per_item: int
) -> list[list[str]]:
    """Group flat decoded sequences back into per-item completion lists."""
    if batch_len < 0 or samples_per_item <= 0:
        raise ValueError("batch_len must be >= 0 and samples_per_item > 0")
    expected = batch_len * samples_per_item
    if len(decoded) != expected:
        raise RuntimeError(f"Expected {expected} generations, got {len(decoded)}")
    return [
        [
            str(text)
            for text in decoded[i * samples_per_item : (i + 1) * samples_per_item]
        ]
        for i in range(batch_len)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligner-id", default=ALIGNER_ID)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--samples-per-item", type=int, default=4)
    parser.add_argument("--per-item-cap", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir (default: private synth_self). Use a v2 dir to preserve S1 artifacts.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.samples_per_item <= 0:
        raise ValueError("--samples-per-item must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evaluation.extractors import extract_answer_for_group
    from evaluation.prompts import format_prompt_for_model

    torch.manual_seed(args.seed)

    paths = [args.suite_dir / f"{group}.jsonl" for group in CHECKABLE_GROUPS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing train files: {missing}")
    items: list[dict[str, Any]] = []
    for path in paths:
        group_items = load_train_items(path, groups=(path.stem,))
        if args.limit_per_group:
            group_items = group_items[: args.limit_per_group]
        items.extend(group_items)
    if not items:
        raise RuntimeError("No checkable train items found")

    tokenizer = AutoTokenizer.from_pretrained(args.aligner_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.aligner_id, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    generations: list[list[str]] = []
    t0 = time.perf_counter()
    total = len(items)
    for offset in range(0, total, args.batch_size):
        batch = items[offset : offset + args.batch_size]
        prompts = [
            format_prompt_for_model(item, tokenizer=tokenizer)[0] for item in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=args.temperature,
                num_return_sequences=args.samples_per_item,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(
            output[:, prompt_len:], skip_special_tokens=True
        )
        generations.extend(
            chunk_generations(decoded, len(batch), args.samples_per_item)
        )
        done = len(generations)
        if done == total or done % 16 < args.batch_size:
            print(
                f"[synth_self] {done}/{total} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    records = score_records(items, generations, extract_answer_for_group)
    kept = select_synthetic(records, per_item_cap=args.per_item_cap)
    stats = selection_stats(records, kept)

    out_dir = args.out_dir or (_private_dir() / "synth_self")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "synthetic_raw.jsonl"
    kept_path = out_dir / "synthetic_kept.jsonl"
    raw_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    kept_path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    config = {
        "step": "synth_self_generation",
        "git_commit": _git_rev(REPO_ROOT),
        "aligner_id": args.aligner_id,
        "samples_per_item": args.samples_per_item,
        "per_item_cap": args.per_item_cap,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "seed": args.seed,
        "stats": stats,
        "raw_sha256": sha256_file(raw_path),
        "kept_sha256": sha256_file(kept_path),
        "train_files": {path.name: sha256_file(path) for path in paths},
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selection stats: {stats}")
    print(f"Wrote {raw_path} and {kept_path}")


if __name__ == "__main__":
    main()
