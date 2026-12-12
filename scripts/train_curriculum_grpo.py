#!/usr/bin/env python3
"""Difficulty-ordered GRPO: staged easy -> medium -> hard training on train items.

Hardware-free here; A runs this on a free T4. The frozen student's pass rates
are probed first (sampled answers scored by the frozen extractor), items are
banded by rate, and GRPO runs stage by stage with steps fixed per stage.
Reward, prompts, scorer and model match the earlier phase-1 GRPO arm; only
item selection/order differs. Validation and locked partitions are untouched;
pass-rate probing reads train items only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.curriculum import STAGES, split_stages, stage_counts  # noqa: E402
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_delta_opd import probe_pass_rates  # noqa: E402
from scripts.train_phase1_grpo import (  # noqa: E402
    MODEL_ID,
    build_rows,
    make_reward_fn,
    sha256_file,
)

CONTEXT_LENGTH = 2048
DEFAULT_STAGE_STEPS = 100
DEFAULT_GENERATIONS = 8
DEFAULT_COMPLETION_TOKENS = 512


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--stage-steps", type=int, default=DEFAULT_STAGE_STEPS)
    parser.add_argument("--num-generations", type=int, default=DEFAULT_GENERATIONS)
    parser.add_argument(
        "--max-completion-tokens", type=int, default=DEFAULT_COMPLETION_TOKENS
    )
    parser.add_argument("--probe-samples", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--checkpoint-steps", type=int, default=25)
    args = parser.parse_args()

    # Unsloth patches transformers at import time, so it must come first.
    from unsloth import FastLanguageModel

    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from kestrel.phase1_rewards import default_extractor

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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

    out_dir = _private_dir() / "curriculum_grpo"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_ID,
        max_seq_length=CONTEXT_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    rates_list = probe_pass_rates(
        items, model, tokenizer, args.probe_samples, args.seed
    )
    pass_rates = {
        str(item["item_id"]): float(rate)
        for item, rate in zip(items, rates_list, strict=True)
    }
    (out_dir / "pass_rates.json").write_text(
        json.dumps(pass_rates, indent=2) + "\n", encoding="utf-8"
    )
    stages = split_stages(items, pass_rates, seed=args.seed)
    counts = stage_counts(stages)
    config = {
        "step": "difficulty_ordered_grpo",
        "git_commit": _git_rev(REPO_ROOT),
        "model_id": MODEL_ID,
        "context_length": CONTEXT_LENGTH,
        "seed": args.seed,
        "stage_steps": args.stage_steps,
        "stages": list(STAGES),
        "num_generations": args.num_generations,
        "probe_samples": args.probe_samples,
        "max_completion_tokens": args.max_completion_tokens,
        "learning_rate": args.learning_rate,
        "stage_counts": counts,
        "train_items": len(items),
        "train_files": {path.name: sha256_file(path) for path in paths},
        "note": (
            "Outcome-only reward, frozen prompts/scorer/model from phase-1 "
            "GRPO; only band selection/order differs. Unsolved (rate 0) and "
            "unprobed items are excluded and counted."
        ),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Stage counts: {counts}", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
        target_modules="all-linear",
        use_gradient_checkpointing=True,
        random_state=args.seed,
    )

    for stage in STAGES:
        stage_items = stages[stage]
        if not stage_items:
            print(f"Stage {stage}: no items, skipped", flush=True)
            continue
        dataset = Dataset.from_list(build_rows(stage_items, tokenizer=tokenizer))
        training_args = GRPOConfig(
            output_dir=str(out_dir / stage),
            learning_rate=args.learning_rate,
            max_steps=args.stage_steps,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_tokens,
            beta=0.0,
            save_steps=args.checkpoint_steps,
            logging_steps=10,
            seed=args.seed,
            report_to="none",
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=make_reward_fn(default_extractor()),
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        print(
            f"Stage {stage}: {len(stage_items)} items, {args.stage_steps} steps",
            flush=True,
        )
        trainer.train()
        trainer.save_model(str(out_dir / stage / "adapter"))
        del trainer

    print(f"Training complete. Adapter and config in {out_dir}")
    print(f"Stage counts: {counts}; seed: {args.seed}")


if __name__ == "__main__":
    main()
