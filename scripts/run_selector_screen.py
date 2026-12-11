#!/usr/bin/env python3
"""Selector/top-1 paired screen on the corpus-grounded knowledge_qa slice.

Hardware-free here; A runs on the RTX 3050. Four interleaved arms share one
session: deployed BM25 top-3, BM25 top-1 only, cross-encoder pick of one of
the top-3, and the single gold passage (ceiling). The oracle diagnostic showed
the gold passage already inside top-3 for every item, so this screen tests
selection precision, not recall. No training, no new weights for the
generator, no gate or threshold change.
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
from kestrel.paired_eval import interleave_items  # noqa: E402
from kestrel.phase1_rewards import load_train_items  # noqa: E402
from kestrel.selector_screen import (  # noqa: E402
    SELECTOR_ARMS,
    arm_summary,
    best_index,
    capture_fraction,
    context_prompt,
    energy_ratio_vs_top3,
    paired_vs_top3,
    selector_verdict,
)
from scripts.run_phase1_validation import (  # noqa: E402
    ENERGY_LABEL,
    IDLE_BASELINE_POWER_W,
    _git_rev,
    _private_dir,
)

BASE_GGUF = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
RERANKER_ID = "BAAI/bge-reranker-base"
CONTEXT_LENGTH = 2048
QA_CAP = 64


def load_cross_encoder(model_id: str) -> Any:
    """Load a CPU cross-encoder reranker (transformers sequence classification)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    return (tokenizer, model, torch)


def rerank_pick(
    encoder: Any, question: str, docs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return the cross-encoder's preferred document."""
    tokenizer, model, torch = encoder
    pairs = [
        (question, f"{doc.get('title', '')}: {doc.get('text', '')}") for doc in docs
    ]
    inputs = tokenizer(
        [pair[0] for pair in pairs],
        [pair[1] for pair in pairs],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        scores = model(**inputs).logits.squeeze(-1).tolist()
    if not isinstance(scores, list):
        scores = [scores]
    return docs[best_index([float(score) for score in scores])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--reranker-id", default=RERANKER_ID)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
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
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--warmup-per-arm", type=int, default=10)
    parser.add_argument("--split-label", default="validation_knowledge_qa")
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
    encoder = load_cross_encoder(args.reranker_id)

    plans: list[dict[str, Any]] = []
    selector_seconds = 0.0
    for item in items:
        metadata = item.get("metadata") or {}
        gold = str(metadata.get("passage") or "").strip()
        if not gold:
            continue
        question = question_text(item)
        hits = retriever.retrieve(question, top_k=args.top_k)
        if not hits:
            continue
        t0 = time.perf_counter()
        picked = rerank_pick(encoder, question, hits)
        selector_seconds += time.perf_counter() - t0
        gold_doc = {
            "rank": 1,
            "title": str(metadata.get("passage_title") or ""),
            "text": gold,
        }
        plans.append(
            {
                "item": item,
                "prompts": {
                    "top3": context_prompt(question, hits),
                    "top1": context_prompt(question, hits[:1]),
                    "reranked": context_prompt(question, [picked]),
                    "oracle": context_prompt(question, [gold_doc]),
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

    warmup_left = {arm: args.warmup_per_arm for arm in SELECTOR_ARMS}
    records: list[dict[str, Any]] = []
    for step, (item_index, arm_index) in enumerate(
        interleave_items(len(plans), len(SELECTOR_ARMS), args.seed), 1
    ):
        arm = SELECTOR_ARMS[arm_index]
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
        if step % 400 == 0:
            print(f"[selector screen] {step}/{len(plans) * 4}", flush=True)

    paired = {
        arm: paired_vs_top3(records, arm, seed=args.seed)
        for arm in ("top1", "reranked", "oracle")
    }
    ratios = {arm: energy_ratio_vs_top3(records, arm) for arm in SELECTOR_ARMS[1:]}
    captures = {arm: capture_fraction(records, arm) for arm in ("top1", "reranked")}
    verdict = selector_verdict(
        reranked_delta_pp=paired["reranked"]["delta_pp"],
        reranked_ci_pp=paired["reranked"]["ci_pp"],
        reranked_energy_ratio=ratios["reranked"],
        top1_delta_pp=paired["top1"]["delta_pp"],
        capture=captures["reranked"],
    )
    report: dict[str, Any] = {
        "step": "selector_top1_screen",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": args.split_label,
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "config": {
            "gguf": str(args.gguf),
            "reranker_id": args.reranker_id,
            "items": len({rec["item_id"] for rec in records}),
            "top_k": args.top_k,
            "context_length": CONTEXT_LENGTH,
            "selector_cpu_seconds": round(selector_seconds, 2),
        },
        "systems": arm_summary(records),
        "paired_vs_top3": paired,
        "energy_ratio_vs_top3": ratios,
        "capture_fraction_of_oracle_net_gain": captures,
        "verdict": verdict,
        "note": (
            "Product-slice screen on knowledge_qa, outside the frozen checkable "
            "800; no G-Q claim. Selector CPU cost is reported as wall seconds "
            "only and is invisible to the GPU NVML ledger. Interleaved paired "
            "arms in one session; relative energy only."
        ),
    }
    out_path = args.out or (_private_dir() / "selector_screen" / "screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Reranked delta {paired['reranked']['delta_pp']} pp, "
        f"top1 delta {paired['top1']['delta_pp']} pp, verdict {verdict['verdict']}"
    )


if __name__ == "__main__":
    main()
