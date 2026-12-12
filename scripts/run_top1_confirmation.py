#!/usr/bin/env python3
"""Top-1 confirmation screen on the never-evaluated policy_test knowledge_qa slice.

Hardware-free here; A runs on the RTX 3050. Two interleaved arms share one
session: deployed BM25 top-3 versus BM25 top-1 only. The validation screen
measured +18.62 pp at 0.3411x J/correct for top-1; this first-use slice
(policy_test knowledge_qa was never run by earlier checkable-group screens)
confirms or refutes that effect out of sample. No training, no gate change.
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

from kestrel.oracle_retrieval import question_text  # noqa: E402
from kestrel.paired_eval import interleave_items, summarize_arm  # noqa: E402
from kestrel.phase1_rewards import load_train_items  # noqa: E402
from kestrel.selector_screen import (  # noqa: E402
    context_prompt,
    energy_ratio_vs_top3,
    paired_vs_top3,
    top1_confirmation_verdict,
)
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
)

BASE_GGUF = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
CONTEXT_LENGTH = 2048
QA_CAP = 64
CONFIRM_ARMS = ("top3", "top1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel_private" / "policy_test",
        help="Partition directory holding knowledge_qa.jsonl (first-use confirmation slice).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        action="append",
        default=None,
        help="BM25 corpus JSONL; repeatable. Defaults to the private wikipedia+fictional pair.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--warmup-per-arm", type=int, default=10)
    parser.add_argument("--split-label", default="policy_test_knowledge_qa_first_use")
    args = parser.parse_args()

    import torch
    from llama_cpp import Llama

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group
    from evaluation.retrieval import BM25Retriever

    torch.manual_seed(args.seed)

    suite_path = args.suite_dir / "knowledge_qa.jsonl"
    if not suite_path.is_file():
        raise FileNotFoundError(f"Missing suite file: {suite_path}")
    items = load_train_items(suite_path, groups=("knowledge_qa",))
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise RuntimeError("No knowledge_qa items found")

    corpus = args.corpus or [
        WORKSPACE_ROOT / "kestrel-eval" / "data" / "wikipedia_abstracts_5k.jsonl",
        WORKSPACE_ROOT / "kestrel-eval" / "data" / "fictional_abstracts_corpus.jsonl",
    ]
    missing = [str(path) for path in corpus if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing corpus files: {missing}")
    retriever = BM25Retriever.from_jsonl(corpus)

    plans: list[dict[str, Any]] = []
    for item in items:
        question = question_text(item)
        hits = retriever.retrieve(question, top_k=3)
        if not hits:
            continue
        plans.append(
            {
                "item": item,
                "prompts": {
                    "top3": context_prompt(question, hits),
                    "top1": context_prompt(question, hits[:1]),
                },
            }
        )
    if not plans:
        raise RuntimeError("No knowledge_qa items with retrieved passages")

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

    warmup_left = {arm: args.warmup_per_arm for arm in CONFIRM_ARMS}
    records: list[dict[str, Any]] = []
    for step, (item_index, arm_index) in enumerate(
        interleave_items(len(plans), len(CONFIRM_ARMS), args.seed), 1
    ):
        arm = CONFIRM_ARMS[arm_index]
        plan = plans[item_index]
        item = plan["item"]
        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        result = llm.create_completion(
            prompt=plan["prompts"][arm],
            max_tokens=QA_CAP,
            temperature=0.0,
            stop=["\n"],
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()
        wall_ms = (t1 - t0) * 1000.0
        gross_j = max(0.0, (mj1 - mj0) / 1000.0)
        net_j = max(0.0, gross_j - IDLE_BASELINE_POWER_W * wall_ms / 1000.0)
        generated = str(result["choices"][0]["text"]).strip()
        tokens = int(result.get("usage", {}).get("completion_tokens", 0))
        if warmup_left[arm] > 0:
            warmup_left[arm] -= 1
            continue
        _, correct = extract_answer_for_group(item, generated)
        records.append(
            {
                "item_id": str(item["item_id"]),
                "group": "knowledge_qa",
                "arm": arm,
                "correct": bool(correct),
                "tokens_generated": tokens,
                "wall_time_ms": round(wall_ms, 2),
                "net_energy_joules": round(net_j, 4),
            }
        )
        if step % 200 == 0:
            print(f"[top1 confirmation] {step}/{len(plans) * 2}", flush=True)

    paired = paired_vs_top3(records, "top1", seed=args.seed)
    ratio = energy_ratio_vs_top3(records, "top1")
    verdict = top1_confirmation_verdict(
        delta_pp=paired["delta_pp"],
        ci_pp=paired["ci_pp"],
        energy_ratio_value=ratio,
    )
    report: dict[str, Any] = {
        "step": "top1_confirmation_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "gguf": str(args.gguf),
            "suite_dir": str(args.suite_dir),
            "items": len({rec["item_id"] for rec in records}),
            "context_length": CONTEXT_LENGTH,
        },
        "systems": {
            arm: summarize_arm([r for r in records if r["arm"] == arm])
            for arm in CONFIRM_ARMS
        },
        "paired_vs_top3": {"top1": paired},
        "energy_ratio_vs_top3": {"top1": ratio},
        "verdict": verdict,
        "note": (
            "First-use confirmation on the policy_test knowledge_qa slice, "
            "which no earlier screen evaluated (they ran checkable groups "
            "only). Prompts overlap the never-evaluated falcon_test "
            "knowledge_qa items; disclosed, and those items were never run. "
            "Product-slice evidence only; no G-Q claim. Relative energy only."
        ),
    }
    out_path = args.out or (_private_dir() / "top1_confirmation" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Top1 delta {paired['delta_pp']} pp, ratio {ratio}, "
        f"verdict {verdict['verdict']}"
    )


if __name__ == "__main__":
    main()
