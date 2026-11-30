#!/usr/bin/env python3
"""Phase 1 early-exit evaluation (hardware-free code; A runs it on the RTX 3050).

Compares greedy single-pass generation with a verifier-gated stop on the
checkable validation split. The threshold is selected on a deterministic
calibration slice only; the remaining items are held out for the reported
comparison. No locked-test reuse and no frozen-gate change.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
KESTREL_EVAL_ROOT = WORKSPACE_ROOT / "kestrel-eval"
if str(KESTREL_EVAL_ROOT) not in sys.path:
    sys.path.append(str(KESTREL_EVAL_ROOT))


def _load_validation_module() -> ModuleType:
    """Load sibling run_phase1_validation even if another repo provides package `scripts`."""
    try:
        from scripts import run_phase1_validation as module

        return module
    except ImportError:
        path = Path(__file__).resolve().with_name("run_phase1_validation.py")
        spec = importlib.util.spec_from_file_location(
            "kestrel_run_phase1_validation", path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}") from None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


from kestrel.early_exit import TokenEarlyExit, select_threshold  # noqa: E402

_val = _load_validation_module()
ENERGY_LABEL = _val.ENERGY_LABEL
GROUP_CAPS = _val.GROUP_CAPS
MODEL_ID = _val.MODEL_ID
_git_rev = _val._git_rev
_private_dir = _val._private_dir
load_items_for_groups = _val.load_items_for_groups
maybe_merge = _val.maybe_merge
summarize = _val.summarize

DEFAULT_CHECK_EVERY = 32
DEFAULT_MIN_TOKENS = 32
DEFAULT_CALIBRATION_FRACTION = 0.25


def calibration_split(
    items: list[dict[str, Any]], fraction: float, seed: int = 20260102
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split items into calibration and held-out evaluation."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("calibration fraction must be between 0 and 1")

    def bucket(item: dict[str, Any]) -> float:
        digest = hashlib.sha256(f"{seed}:{item['item_id']}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    calibration = [item for item in items if bucket(item) < fraction]
    evaluation = [item for item in items if bucket(item) >= fraction]
    if not calibration or not evaluation:
        raise ValueError("calibration split produced an empty side")
    return calibration, evaluation


def paired_summary(
    baseline: list[dict[str, Any]], gated: list[dict[str, Any]]
) -> dict[str, Any]:
    """Privacy-clean comparison of two per-item record lists."""
    if len(baseline) != len(gated):
        raise ValueError("baseline and gated records must have the same length")
    a, b = summarize(baseline), summarize(gated)
    return {
        "baseline": a,
        "gated": b,
        "delta_accuracy_pp": round(b["accuracy_pct"] - a["accuracy_pct"], 2),
        "delta_joules_per_correct": (
            round(b["net_joules_per_correct"] - a["net_joules_per_correct"], 2)
            if a["net_joules_per_correct"] is not None
            and b["net_joules_per_correct"] is not None
            else None
        ),
        "tokens_saved": sum(
            x["tokens_generated"] - y["tokens_generated"]
            for x, y in zip(baseline, gated)
        ),
    }


def find_final_norm(model: Any) -> Any:
    """Locate the final RMSNorm whose output is the residual stream for scoring."""
    candidates = [
        module
        for name, module in model.named_modules()
        if name == "norm" or name.endswith(".norm")
    ]
    if not candidates:
        raise RuntimeError("could not locate a final norm module for verifier features")
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=WORKSPACE_ROOT / "kestrel-eval" / "suite" / "validation",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument(
        "--calibration-fraction", type=float, default=DEFAULT_CALIBRATION_FRACTION
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--check-every", type=int, default=DEFAULT_CHECK_EVERY)
    parser.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    parser.add_argument("--merge-adapter", action="store_true")
    parser.add_argument("--limit-per-group", type=int, default=None)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        StoppingCriteria,
        StoppingCriteriaList,
    )

    from energy.harness import read_gpu_energy_mj
    from evaluation.extractors import extract_answer_for_group
    from evaluation.metrics import get_vram_breakdown_mb
    from evaluation.prompts import format_prompt_for_model
    from kestrel.verifier import VerifierExample, VerifierFeatures, temperature_scale
    from kestrel.verifier_numpy import NumpyLogisticHead

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    groups = tuple(GROUP_CAPS)
    items = load_items_for_groups(args.suite_dir, groups, args.limit_per_group)
    calibration, evaluation = calibration_split(
        items, args.calibration_fraction, args.seed
    )

    train_cache = REPO_ROOT / "reports" / ".cache_train_examples.jsonl"
    step3_json = REPO_ROOT / "reports" / "verifier_step3.json"
    train_examples = [
        VerifierExample(
            item_id=d["item_id"],
            split="train",
            features=VerifierFeatures(
                last_token_hidden=tuple(d["features"]["last_token_hidden"])
            ),
            correct=bool(d["correct"]),
        )
        for d in map(json.loads, train_cache.open(encoding="utf-8"))
    ]
    head = NumpyLogisticHead()
    head.fit(train_examples)
    temperature = float(
        json.loads(step3_json.read_text(encoding="utf-8")).get("temperature", 2.0)
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map=args.device,
        local_files_only=True,
    )
    model = maybe_merge(
        PeftModel.from_pretrained(base, str(args.adapter_dir)).eval(),
        args.merge_adapter,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_mb = float(get_vram_breakdown_mb().get("nvml_process_used_mb") or 0.0)

    class HiddenCapture:
        def __init__(self) -> None:
            self.last: tuple[float, ...] | None = None
            self.at_checkpoint: tuple[float, ...] | None = None
            self.seen = 0

        def hook(self, _module: Any, _inputs: Any, output: Any) -> None:
            tensor = output if torch.is_tensor(output) else output[0]
            vector = tensor[0, -1, :].detach().float().cpu().tolist()
            self.last = tuple(vector)
            self.seen += 1
            if self.seen == args.check_every:
                self.at_checkpoint = self.last

    capture = HiddenCapture()
    handle = find_final_norm(model).register_forward_hook(capture.hook)

    class VerifierStoppingCriteria(StoppingCriteria):
        def __init__(
            self, item: dict[str, Any], prompt_len: int, policy: TokenEarlyExit
        ) -> None:
            self.item = item
            self.prompt_len = prompt_len
            self.policy = policy

        def __call__(self, input_ids: Any, scores: Any, **_: Any) -> bool:
            if capture.last is None:
                return False
            tokens = int(input_ids.shape[-1] - self.prompt_len)
            text = tokenizer.decode(
                input_ids[0, self.prompt_len :], skip_special_tokens=True
            )
            answer, _ = extract_answer_for_group(self.item, text)
            raw = head.predict(VerifierFeatures(last_token_hidden=capture.last))
            calibrated = float(temperature_scale([raw], temperature)[0])
            return self.policy.update(
                tokens_generated=tokens,
                verifier_score=calibrated,
                answer_extractable=answer is not None,
            ).stop

    def generate(
        item: dict[str, Any], stopping_criteria: Any | None = None
    ) -> dict[str, Any]:
        group = str(item["group"])
        cap = GROUP_CAPS[group]
        prompt, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": cap,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if group in ("science_mcq", "knowledge_mcq"):
            gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id, 198, 271]
        if stopping_criteria is not None:
            gen_kwargs["stopping_criteria"] = (
                StoppingCriteriaList([stopping_criteria])
                if isinstance(stopping_criteria, StoppingCriteria)
                else stopping_criteria
            )

        torch.cuda.synchronize()
        mj0 = read_gpu_energy_mj()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        mj1 = read_gpu_energy_mj()
        wall_ms = (t1 - t0) * 1000.0
        gross_j = (
            max(0.0, (mj1 - mj0) / 1000.0)
            if mj0 is not None and mj1 is not None
            else 0.0
        )
        net_j = max(0.0, gross_j - 6.1444 * wall_ms / 1000.0)
        in_len = inputs.input_ids.shape[1]
        gen_len = int(out.shape[1] - in_len)
        text = tokenizer.decode(out[0, in_len:], skip_special_tokens=True).strip()
        _, correct = extract_answer_for_group(item, text)
        return {
            "item_id": str(item["item_id"]),
            "group": group,
            "correct": bool(correct),
            "tokens_generated": gen_len,
            "truncated": gen_len >= cap,
            "wall_time_ms": round(wall_ms, 2),
            "net_energy_joules": round(net_j, 4),
        }

    # Threshold calibration: score one checkpoint per calibration item, full generation.
    cal_scores: list[float] = []
    cal_labels: list[bool] = []
    for item in calibration:
        capture.last = None
        capture.at_checkpoint = None
        capture.seen = 0
        rec = generate(item)
        if capture.at_checkpoint is not None:
            raw = head.predict(
                VerifierFeatures(last_token_hidden=capture.at_checkpoint)
            )
            cal_scores.append(float(temperature_scale([raw], temperature)[0]))
            cal_labels.append(rec["correct"])
    threshold = args.threshold
    threshold_source = "caller"
    if threshold is None:
        if not cal_scores:
            raise RuntimeError("no calibration scores collected")
        threshold = select_threshold(cal_scores, cal_labels, min_precision=0.95)
        threshold_source = "validation_calibration_slice"

    baseline_records: list[dict[str, Any]] = []
    gated_records: list[dict[str, Any]] = []
    for item in evaluation:
        baseline_records.append(generate(item))
        capture.last = None
        capture.at_checkpoint = None
        capture.seen = 0
        policy = TokenEarlyExit(
            threshold,
            min_tokens=args.min_tokens,
            check_every=args.check_every,
            max_tokens=GROUP_CAPS[str(item["group"])],
        )
        prompt_text, _, _ = format_prompt_for_model(item, tokenizer=tokenizer)
        prompt_len = int(tokenizer(prompt_text, return_tensors="pt").input_ids.shape[1])
        criteria = StoppingCriteriaList(
            [VerifierStoppingCriteria(item, prompt_len, policy)]
        )
        gated_records.append(generate(item, stopping_criteria=criteria))

    handle.remove()
    report = {
        "step": "phase1_early_exit",
        "status": "RUN",
        "energy_label": ENERGY_LABEL,
        "split": "validation_checkable",
        "git_commit": _git_rev(REPO_ROOT),
        "seed": args.seed,
        "nvml_vram_mb": vram_mb,
        "config": {
            "model_id": MODEL_ID,
            "adapter_dir": str(args.adapter_dir),
            "adapter_merged": args.merge_adapter,
            "threshold": threshold,
            "threshold_source": threshold_source,
            "calibration_items": len(calibration),
            "evaluation_items": len(evaluation),
            "check_every": args.check_every,
            "min_tokens": args.min_tokens,
            "group_caps": GROUP_CAPS,
        },
        "comparison": paired_summary(baseline_records, gated_records),
        "note": (
            "Validation-only comparison. Threshold selected on a deterministic "
            "calibration slice only. No locked-test reuse, no frozen-gate change."
        ),
    }
    out_path = args.out or (
        _private_dir() / "phase1_early_exit" / "early_exit_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Threshold: {threshold} ({threshold_source})")


if __name__ == "__main__":
    main()
