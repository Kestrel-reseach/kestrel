#!/usr/bin/env python3
"""Research branch: parametric imitation of SSD retrieval.

Hardware-free here; A runs on a free T4. The student is trained on train
knowledge-QA prompts that contain retrieved evidence, then evaluated on
validation questions with no evidence in the prompt. No locked/reserve data,
no threshold or gate change, no external API.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.memory_imitation import build_store_prompt  # noqa: E402
from kestrel.phase1_rewards import load_train_items  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_phase1_grpo import sha256_file  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--base-model-id", default=DEFAULT_MODEL)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from scripts.run_step5_knowledge_store import MiniLMVectorizer

    from kestrel.knowledge_store import KnowledgeStore

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    path = args.suite_dir / "knowledge_qa.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing train file: {path}")
    items = load_train_items(path, groups=("knowledge_qa",))
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise RuntimeError("No train knowledge_qa items found")

    vectorizer = MiniLMVectorizer()
    store = KnowledgeStore(args.store_dir, vectorizer=vectorizer)
    store.load_chunks()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        quantization_config=bnb_cfg,
        device_map=device,
        local_files_only=True,
    )
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.train()

    out_dir = args.out_dir or (_private_dir() / "memory_imitation")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "step": "memory_imitation",
        "git_commit": _git_rev(REPO_ROOT),
        "base_model_id": args.base_model_id,
        "store_dir": str(args.store_dir),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "train_items": len(items),
        "train_file_sha256": sha256_file(path),
        "split": "train_knowledge_qa",
        "locked_items": 0,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate
    )
    order = [i % len(items) for i in range(args.max_steps)]
    for step, index in enumerate(order, 1):
        item = items[index]
        question = str(item.get("question") or item.get("prompt", "")).strip()
        hit = store.lookup(question, top_k=1)
        context = hit.chunk.text if hit.chunk else ""
        prompt = build_store_prompt(tokenizer, question, context)
        answer = str(item["target"]).strip()
        prompt_ids = tokenizer(prompt, return_tensors="pt").to(model.device)
        answer_ids = tokenizer(
            answer, return_tensors="pt", add_special_tokens=False
        ).to(model.device)
        input_ids = torch.cat([prompt_ids.input_ids, answer_ids.input_ids], dim=1)
        labels = torch.full_like(input_ids, -100)
        labels[:, prompt_ids.input_ids.shape[1] :] = answer_ids.input_ids
        loss = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
        ).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == 1:
            print(
                f"[memory imitation] {step}/{args.max_steps} loss={loss.item():.4f}",
                flush=True,
            )
        if step % 50 == 0:
            model.save_pretrained(str(out_dir / f"checkpoint_{step}"))
    model.save_pretrained(str(out_dir / "adapter"))
    print(f"Training complete: {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
