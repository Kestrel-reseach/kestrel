#!/usr/bin/env python3
"""V2 rank 2 training: sampled-token on-policy distillation into the student.

Hardware-free here; A runs this on a free Colab T4. The student samples its own
rollouts from the checkable **train** partition; a frozen teacher scores those
tokens and the reverse-KL gradient trains a fresh LoRA on the student. No task
reward, no threshold tuning, no validation or locked data, no product-path
change. All heavy imports live in main() so the helpers are unit-testable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
# Insert the foreign root first so REPO_ROOT ends up at sys.path[0].
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.opd import completion_token_logprobs, opd_loss, train_order  # noqa: E402
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.train_phase1_grpo import sha256_file  # noqa: E402

STUDENT_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"
CONTEXT_LENGTH = 2048
# Training rollout caps, fixed before any result. Not the evaluation caps.
ROLLOUT_CAPS: dict[str, int] = {
    "math": 256,
    "science_mcq": 32,
    "knowledge_mcq": 32,
    "code": 256,
}


def _private_dir() -> Path:
    configured = os.environ.get("KESTREL_PRIVATE_DIR")
    return (
        Path(configured).resolve()
        if configured
        else (WORKSPACE_ROOT / "kestrel_private").resolve()
    )


def _git_rev(path: Path) -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-id", default=STUDENT_ID)
    parser.add_argument("--teacher-id", default=TEACHER_ID)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--checkpoint-steps", type=int, default=50)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from evaluation.prompts import format_prompt_for_model

    random.seed(args.seed)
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

    student_tok = AutoTokenizer.from_pretrained(args.student_id, local_files_only=True)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_id, local_files_only=True)
    probe = "The answer is 42. def f(x): return x + 1\n"
    if student_tok.get_vocab() != teacher_tok.get_vocab() or student_tok.encode(
        probe
    ) != teacher_tok.encode(probe):
        raise RuntimeError(
            "Teacher and student tokenizers differ; OPD logits would be misaligned"
        )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    student = AutoModelForCausalLM.from_pretrained(
        args.student_id,
        quantization_config=bnb_cfg,
        device_map=device,
        local_files_only=True,
    )
    student.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student, lora_cfg)
    student.train()

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_id,
        quantization_config=bnb_cfg,
        device_map=device,
        local_files_only=True,
    )
    teacher.eval()
    teacher.requires_grad_(False)

    out_dir = args.out_dir or (_private_dir() / "phase2_opd")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "step": "v2_rank2_opd",
        "git_commit": _git_rev(REPO_ROOT),
        "student_id": args.student_id,
        "teacher_id": args.teacher_id,
        "tokenizer_match": True,
        "context_length": CONTEXT_LENGTH,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "rollout_caps": ROLLOUT_CAPS,
        "train_items": len(items),
        "train_file_sha256": {path.name: sha256_file(path) for path in paths},
        "split": "train_checkable",
        "locked_items": 0,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    order = train_order(len(items), args.max_steps, args.seed)
    log_path = out_dir / "train_log.jsonl"
    started = time.perf_counter()

    for step, index in enumerate(order, 1):
        item = items[index]
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=student_tok)
        enc = student_tok(prompt, return_tensors="pt").to(student.device)
        in_len = int(enc.input_ids.shape[1])
        if in_len + ROLLOUT_CAPS[group] > CONTEXT_LENGTH:
            raise RuntimeError(f"Prompt plus rollout cap exceeds {CONTEXT_LENGTH}")

        with torch.no_grad():
            out = student.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=ROLLOUT_CAPS[group],
                pad_token_id=student_tok.eos_token_id,
            )
        ids = out
        mask = torch.ones_like(ids)

        student_logits = student(input_ids=ids, attention_mask=mask).logits
        student_lp = completion_token_logprobs(student_logits.float(), ids, in_len)
        with torch.no_grad():
            teacher_logits = teacher(input_ids=ids, attention_mask=mask).logits
            teacher_lp = completion_token_logprobs(teacher_logits.float(), ids, in_len)
        loss = opd_loss(student_lp, teacher_lp)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == 1:
            with torch.no_grad():
                reward = float((student_lp - teacher_lp).mean().item())
                s_lp = float(student_lp.mean().item())
                t_lp = float(teacher_lp.mean().item())
            row = {
                "step": step,
                "group": group,
                "tokens": int(ids.shape[1] - in_len),
                "mean_reward": round(reward, 5),
                "mean_student_logprob": round(s_lp, 5),
                "mean_teacher_logprob": round(t_lp, 5),
                "loss": round(float(loss.item()), 5),
                "elapsed_s": round(time.perf_counter() - started, 2),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            print(
                f"[phase2 opd] step {step}/{args.max_steps} "
                f"reward={reward:.4f} loss={loss.item():.4f}",
                flush=True,
            )

        if step % args.checkpoint_steps == 0:
            ckpt = out_dir / f"checkpoint_{step}"
            student.save_pretrained(str(ckpt))
            print(f"[phase2 opd] checkpoint: {ckpt}", flush=True)

    adapter_dir = out_dir / "adapter"
    student.save_pretrained(str(adapter_dir))
    print(f"Training complete. Adapter in {adapter_dir}")
    print(f"Train items: {len(items)}; steps: {args.max_steps}; seed: {args.seed}")


if __name__ == "__main__":
    main()
