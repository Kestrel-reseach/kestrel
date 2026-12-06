#!/usr/bin/env python3
"""V2-next training: Delta-OPD (or plain OPD control) on the train partition.

Hardware-free here; A runs this on a free T4. The student samples its own
rollouts from hard-but-solvable train items. Arm a1 uses a post-RL teacher;
arm a2 distils the teacher's post-training policy shift relative to its own
base checkpoint. The pair is base -> instruct rather than a pure RL pair,
because both share the student's tokenizer byte-for-byte. No validation tuning, no threshold, no locked or reserve data.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.opd import (  # noqa: E402
    completion_token_logprobs,
    delta_opd_loss,
    opd_loss,
    select_hard_items,
    train_order,
)
from kestrel.phase1_rewards import CHECKABLE_GROUPS, load_train_items  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_phase1_grpo import sha256_file  # noqa: E402
from scripts.train_phase2_opd import CONTEXT_LENGTH, ROLLOUT_CAPS  # noqa: E402

STUDENT_ID = "Qwen/Qwen2.5-1.5B-Instruct"
POST_TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"
PRE_TEACHER_ID = "Qwen/Qwen2.5-7B"
PROBE_CAP = 128


def probe_pass_rates(
    items: list[dict[str, Any]], model: Any, tokenizer: Any, samples: int, seed: int
) -> list[float]:
    """Score the frozen student's sampled answers with the frozen extractor."""
    from evaluation.extractors import extract_answer_for_group
    from evaluation.prompts import format_prompt_for_model

    import torch

    rates: list[float] = []
    for item in items:
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        hits = 0
        for _ in range(samples):
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    max_new_tokens=PROBE_CAP,
                    pad_token_id=tokenizer.eos_token_id,
                )
            in_len = int(enc.input_ids.shape[1])
            text = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
            _, correct = extract_answer_for_group(item, text)
            hits += int(bool(correct))
        rates.append(hits / samples)
    return rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("a1", "a2"), required=True)
    parser.add_argument("--student-id", default=STUDENT_ID)
    parser.add_argument("--post-teacher-id", default=POST_TEACHER_ID)
    parser.add_argument("--pre-teacher-id", default=PRE_TEACHER_ID)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "train",
    )
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--hard-items", type=int, default=128)
    parser.add_argument("--probe-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--checkpoint-steps", type=int, default=50)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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

    def load_frozen(model_id: str) -> Any:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map=device,
            local_files_only=True,
        )
        model.eval()
        model.requires_grad_(False)
        return model

    post_teacher = load_frozen(args.post_teacher_id)
    pre_teacher = load_frozen(args.pre_teacher_id) if args.arm == "a2" else None
    for teacher in (post_teacher, pre_teacher):
        if teacher is None:
            continue
        teacher_tok = AutoTokenizer.from_pretrained(
            teacher.name_or_path, local_files_only=True
        )
        probe = "The answer is 42. def f(x): return x + 1\n"
        if student_tok.get_vocab() != teacher_tok.get_vocab():
            raise RuntimeError(f"Teacher tokenizer mismatch: {teacher.name_or_path}")
        if student_tok.encode(probe) != teacher_tok.encode(probe):
            raise RuntimeError(f"Teacher tokenisation mismatch: {teacher.name_or_path}")

    print("Probing frozen student for hard-but-solvable items...", flush=True)
    student.eval()
    rates = probe_pass_rates(items, student, student_tok, args.probe_samples, args.seed)
    # Caching is disabled only for the training forwards, not the 3,200 probe
    # generations (which otherwise take hours without KV reuse).
    student.config.use_cache = False
    student = get_peft_model(
        student,
        LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    student.train()
    chosen = select_hard_items(rates, args.hard_items, args.seed)
    if not chosen:
        raise RuntimeError("No hard-but-solvable train items found")
    hard_items = [items[i] for i in chosen]
    print(f"Selected {len(hard_items)} hard items", flush=True)

    out_dir = args.out_dir or (_private_dir() / "delta_opd" / args.arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "step": "delta_opd",
        "arm": args.arm,
        "git_commit": _git_rev(REPO_ROOT),
        "student_id": args.student_id,
        "post_teacher_id": args.post_teacher_id,
        "pre_teacher_id": args.pre_teacher_id if args.arm == "a2" else None,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "context_length": CONTEXT_LENGTH,
        "rollout_caps": ROLLOUT_CAPS,
        "probe_samples": args.probe_samples,
        "probe_cap": PROBE_CAP,
        "hard_items": len(hard_items),
        "train_items": len(items),
        "train_file_sha256": {path.name: sha256_file(path) for path in paths},
        "split": "train_checkable",
        "locked_items": 0,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad], lr=args.learning_rate
    )
    order = train_order(len(hard_items), args.max_steps, args.seed)
    log_path = out_dir / "train_log.jsonl"
    started = time.perf_counter()

    for step, index in enumerate(order, 1):
        item = hard_items[index]
        group = str(item["group"])
        prompt, _, _ = format_prompt_for_model(item, tokenizer=student_tok)
        enc = student_tok(prompt, return_tensors="pt").to(student.device)
        in_len = int(enc.input_ids.shape[1])
        if in_len + ROLLOUT_CAPS[group] > CONTEXT_LENGTH:
            raise RuntimeError("Prompt plus rollout cap exceeds context length")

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
        student_lp = completion_token_logprobs(student_logits, ids, in_len)
        with torch.no_grad():
            post_logits = post_teacher(input_ids=ids, attention_mask=mask).logits
            post_lp = completion_token_logprobs(post_logits, ids, in_len)
            del post_logits
            pre_lp = None
            if args.arm == "a2":
                assert pre_teacher is not None
                pre_logits = pre_teacher(input_ids=ids, attention_mask=mask).logits
                pre_lp = completion_token_logprobs(pre_logits, ids, in_len)
                del pre_logits
        # Loss must be built outside no_grad so gradients reach the student LoRA.
        if args.arm == "a2":
            assert pre_lp is not None
            loss = delta_opd_loss(student_lp, post_lp, pre_lp, clamp=1.0)
        else:
            loss = opd_loss(student_lp, post_lp)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == 1:
            row = {
                "step": step,
                "arm": args.arm,
                "group": group,
                "tokens": int(ids.shape[1] - in_len),
                "loss": round(float(loss.item()), 5),
                "elapsed_s": round(time.perf_counter() - started, 2),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            print(
                f"[delta opd {args.arm}] step {step}/{args.max_steps} loss={loss.item():.4f}",
                flush=True,
            )
        if step % args.checkpoint_steps == 0:
            student.save_pretrained(str(out_dir / f"checkpoint_{step}"))

    student.save_pretrained(str(out_dir / "adapter"))
    print(f"Training complete: {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
