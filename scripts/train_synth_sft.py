#!/usr/bin/env python3
"""LoRA SFT on rejection-sampled synthetic completions (SynthSelf arm).

Hardware-free here; A runs this on a free T4. Input is the private
``synthetic_kept.jsonl`` from ``generate_synth_self.py`` joined back to the
public train items for canonical prompts. Saves only an adapter (private);
merging/export follows the existing v2 pipeline. No validation data is read.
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

from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_phase1_grpo import MODEL_ID, build_rows, sha256_file  # noqa: E402

CONTEXT_LENGTH = 2048


def build_sft_rows(
    items_by_id: dict[str, dict[str, Any]],
    kept: list[dict[str, Any]],
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Join kept synthetic completions to canonical train prompts."""
    wanted = {str(row["item_id"]) for row in kept}
    items = [item for item_id, item in items_by_id.items() if item_id in wanted]
    prompts = {row["item_id"]: row["prompt"] for row in build_rows(items, tokenizer)}
    rows: list[dict[str, Any]] = []
    for record in kept:
        item_id = str(record["item_id"])
        if item_id not in prompts:
            continue
        rows.append(
            {
                "prompt": prompts[item_id],
                "completion": str(record["completion"]),
                "item_id": item_id,
                "group": str(record.get("group", "")),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic",
        type=Path,
        default=_private_dir() / "synth_self" / "synthetic_kept.jsonl",
    )
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir (default: private synth_self_sft). Use a v2 dir to preserve S1 adapter.",
    )
    args = parser.parse_args()

    # Unsloth patches transformers at import time, so it must come first.
    from unsloth import FastLanguageModel

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.synthetic.is_file():
        raise FileNotFoundError(f"Missing synthetic file: {args.synthetic}")
    kept = [
        json.loads(line)
        for line in args.synthetic.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not kept:
        raise RuntimeError("No kept synthetic completions")

    paths = [args.suite_dir / f"{group}.jsonl" for group in CHECKABLE_GROUPS]
    items_by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing train file: {path}")
        for item in load_train_items(path, groups=(path.stem,)):
            items_by_id[str(item["item_id"])] = item

    out_dir = args.out_dir or (_private_dir() / "synth_self_sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_ID,
        max_seq_length=CONTEXT_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
        target_modules="all-linear",
        use_gradient_checkpointing=True,
        random_state=args.seed,
    )
    rows = build_sft_rows(items_by_id, kept, tokenizer=tokenizer)
    if not rows:
        raise RuntimeError(
            "No SFT rows after joining synthetic completions to train items"
        )
    dataset = Dataset.from_list(rows)
    config = {
        "step": "synth_self_sft",
        "git_commit": _git_rev(REPO_ROOT),
        "model_id": MODEL_ID,
        "context_length": CONTEXT_LENGTH,
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "sft_rows": len(rows),
        "synthetic_sha256": sha256_file(args.synthetic),
        "train_files": {path.name: sha256_file(path) for path in paths},
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    training_args = SFTConfig(
        output_dir=str(out_dir),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=10,
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    print(f"SFT complete on {len(rows)} rows. Adapter in {out_dir}")


if __name__ == "__main__":
    main()
