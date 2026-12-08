#!/usr/bin/env python3
"""Evaluate the looped-core toy across depths with matched-FLOPs accounting.

Hardware-free here; A runs on a free T4. Three independent seeds, synthetic
held-out items only, no validation/locked data, no product claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kestrel.looped_toy.core import (  # noqa: E402
    ToyConfig,
    choose_depth,
    dense_width_for_matched_flops,
    loop_flops,
    make_synthetic_pairs,
)
from kestrel.paired_eval import paired_bootstrap_ci  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_looped_toy import build_model  # noqa: E402

SEEDS = (20260102, 20260103, 20260104)
THRESHOLD = 0.5
MAX_DEPTH = 4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = ToyConfig()
    _, torch = build_model(config)
    held = make_synthetic_pairs(args.items, 20260105)
    a_tensor = torch.tensor([x[0] for x in held])
    b_tensor = torch.tensor([x[1] for x in held])
    targets = torch.tensor([x[2] for x in held])
    results: dict[str, Any] = {}
    for seed in SEEDS:
        model_dir = _private_dir() / "looped_toy" / str(seed)
        state_path = model_dir / "model.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing toy checkpoint: {state_path}")
        model, _ = build_model(config)
        model.load_state_dict(
            torch.load(state_path, map_location="cpu", weights_only=True)
        )
        model.eval()

        def run_depth(depth: int) -> tuple[list[bool], list[float]]:
            with torch.no_grad():
                logits = model(a_tensor, b_tensor, depth)
                probs = torch.softmax(logits, dim=-1)
            conf = probs.max(dim=-1).values.tolist()
            correct = [bool(p) for p in (logits.argmax(dim=-1) == targets).tolist()]
            return correct, [float(x) for x in conf]

        depths: dict[str, Any] = {}
        for depth in range(1, MAX_DEPTH + 1):
            correct, _ = run_depth(depth)
            depths[str(depth)] = {
                "accuracy_pct": round(sum(correct) / len(correct) * 100, 2),
                "flops": loop_flops(config, depth),
            }
        fixed_correct, _ = run_depth(config.loops)
        _, first_conf = run_depth(1)
        gated_correct: list[bool] = []
        for conf, a, b, target in zip(first_conf, a_tensor, b_tensor, targets):
            depth = choose_depth(conf, args.threshold, MAX_DEPTH)
            with torch.no_grad():
                logits = model(a.unsqueeze(0), b.unsqueeze(0), depth)
            gated_correct.append(bool((logits.argmax(dim=-1).item()) == target.item()))

        diffs = [float(g) - float(f) for g, f in zip(gated_correct, fixed_correct)]
        ci = paired_bootstrap_ci(diffs, seed=seed)
        results[str(seed)] = {
            "depths": depths,
            "gated_accuracy_pct": round(
                sum(gated_correct) / len(gated_correct) * 100, 2
            ),
            "gated_minus_fixed_pp": round(sum(diffs) / len(diffs) * 100, 2),
            "paired_ci_pp": list(ci),
            "matched_dense_width": dense_width_for_matched_flops(config, config.loops),
        }

    report = {
        "step": "looped_toy_eval",
        "status": "RUN",
        "git_commit": _git_rev(REPO_ROOT),
        "threshold": args.threshold,
        "items": args.items,
        "seeds": list(SEEDS),
        "results": results,
        "note": (
            "Synthetic held-out tasks only. Research falsification: a pass "
            "requires gated > fixed trained depth at matched FLOPs with paired "
            "CI excluding zero across all seeds; otherwise publish negative."
        ),
    }
    out_path = args.out or (_private_dir() / "looped_toy" / "eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
