#!/usr/bin/env python3
"""Kestrel-Lite v1.1 working demo: retrieval-grounded local assistant.

Hardware-free assembly (retrieval prompt construction) is unit-tested; the
LLM call loads lazily inside main(). The demo answers questions from a BM25
top-1 passage (the confirmed deployed retrieval width) using the adopted S1
GGUF, and prints latency/token counts per answer. Memory write-gating and
the calibrated verifier are project components; this demo exercises the
retrieval + generation path end to end.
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

from kestrel.selector_screen import context_prompt  # noqa: E402

DEFAULT_QUESTIONS = (
    "When was Dave Winer born?",
    "Who wrote the novel Pride and Prejudice?",
    "What is the capital of Australia?",
)


def assemble_prompt(
    question: str, hits: list[dict[str, Any]], *, top_k: int = 1
) -> str:
    """Build the deployed retrieval-grounded prompt for one question."""
    if not hits:
        return f"Context:\n\nQuestion: {question}\nAnswer:"
    return context_prompt(question, hits[:top_k])


def answer_question(
    llm: Any,
    question: str,
    retriever: Any,
    *,
    top_k: int = 1,
    max_tokens: int = 128,
) -> dict[str, Any]:
    """Answer one question with top-k retrieval; returns answer + telemetry."""
    hits = retriever.retrieve(question, top_k=top_k)
    prompt = assemble_prompt(question, hits, top_k=top_k)
    t0 = time.perf_counter()
    result = llm.create_completion(
        prompt=prompt, max_tokens=max_tokens, temperature=0.0, stop=["\n"]
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = str(result["choices"][0]["text"]).strip()
    tokens = int(result.get("usage", {}).get("completion_tokens", 0))
    return {
        "question": question,
        "answer": text,
        "retrieval_hits": len(hits),
        "tokens_generated": tokens,
        "latency_ms": round(wall_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf", type=Path, required=True, help="S1 GGUF (adopted base)."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        action="append",
        default=None,
        help="BM25 corpus JSONL; repeatable. Defaults to the private wiki+fictional pair.",
    )
    parser.add_argument("--question", action="append", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from llama_cpp import Llama

    from evaluation.retrieval import BM25Retriever

    corpus = args.corpus or [
        WORKSPACE_ROOT / "kestrel-eval" / "data" / "wikipedia_abstracts_5k.jsonl",
        WORKSPACE_ROOT / "kestrel-eval" / "data" / "fictional_abstracts_corpus.jsonl",
    ]
    missing = [str(p) for p in corpus if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing corpus files: {missing}")
    retriever = BM25Retriever.from_jsonl(corpus)
    llm = Llama(model_path=str(args.gguf), n_ctx=2048, n_gpu_layers=-1, verbose=False)

    questions = args.question or list(DEFAULT_QUESTIONS)
    results = [
        answer_question(llm, q, retriever, max_tokens=args.max_tokens)
        for q in questions
    ]
    for row in results:
        print(f"Q: {row['question']}")
        print(
            f"A: {row['answer']}  ({row['tokens_generated']} tok, {row['latency_ms']} ms, hits={row['retrieval_hits']})"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
