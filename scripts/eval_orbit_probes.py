#!/usr/bin/env python3
"""Evaluate pretrained Orbit-Core checkpoints on Suite v3 depth probes (eval-only).

Loads one pretrained checkpoint (B0/B1/O1/O2/O3) and measures both greedy
exact-match accuracy and teacher-forced target-token cross-entropy loss across
depths 2..12 and probe families without performing any gradient updates or
writing raw probe text into outputs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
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

from kestrel.orbit_core import (  # noqa: E402
    OrbitConfig,
    matched_pairs,
    variant_accounting,
)
from kestrel.orbit_probes import (  # noqa: E402
    aggregate_probe_metrics,
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
    resolve_variant_eval_config,
)
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402
from scripts.train_orbit_pilot import build_pilot_model, resolve_d_ff  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_state_dict(
    ckpt: Any, ckpt_path: Path
) -> tuple[dict[str, Any], int | None]:
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint in {ckpt_path}, got {type(ckpt)}")
    for key in ("model", "model_state_dict", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            step = ckpt.get("step")
            return ckpt[key], int(step) if step is not None else None
    raise ValueError(
        f"Checkpoint {ckpt_path} missing 'model'/'model_state_dict'/'state_dict' key"
    )


def evaluate_checkpoint_on_probes(
    *,
    ckpt_path: Path,
    variant: str,
    probes_path: Path,
    tokenizer_path: Path,
    d_model: int = 768,
    d_ff: int | None = None,
    n_layers: int = 14,
    n_heads: int = 12,
    loop_count: int = 6,
    max_seq: int = 512,
    max_new_tokens: int = 16,
    max_shallow_depth: int = 4,
    bf16: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run eval-only Suite v3 depth probe scoring on a saved Orbit checkpoint."""
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    for path in (ckpt_path, probes_path, tokenizer_path):
        assert_not_locked_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input file: {path}")

    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    bpe = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(bpe.get_vocab_size())
    resolved_d_ff = resolve_d_ff(d_model, d_ff)
    base_cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=d_model,
        n_layers_total=n_layers,
        n_heads=n_heads,
        d_ff=resolved_d_ff,
        max_seq=max_seq,
        loop_count=loop_count,
    )
    model_cfg = resolve_variant_eval_config(base_cfg, variant)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict, ckpt_step = _extract_state_dict(ckpt, ckpt_path)
    if "embed.weight" not in state_dict or "pos.weight" not in state_dict:
        raise ValueError(f"Checkpoint {ckpt_path} missing embed.weight or pos.weight")

    ckpt_vocab, ckpt_d_model = state_dict["embed.weight"].shape
    ckpt_max_seq, ckpt_pos_d = state_dict["pos.weight"].shape
    if (ckpt_vocab, ckpt_d_model, ckpt_pos_d, ckpt_max_seq) != (
        vocab_size,
        d_model,
        d_model,
        max_seq,
    ):
        raise ValueError(
            "Checkpoint shape mismatch against config/tokenizer: "
            f"ckpt embed=({ckpt_vocab}, {ckpt_d_model}) pos=({ckpt_max_seq}, {ckpt_pos_d}) "
            f"vs tokenizer/config vocab={vocab_size} d_model={d_model} max_seq={max_seq}"
        )

    items = load_probe_items(probes_path)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        items = items[:limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    model = build_pilot_model(model_cfg, variant, use_checkpoint=False)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if bf16 and device == "cuda"
        else contextlib.nullcontext()
    )

    def encode_fn(text: str) -> list[int]:
        return [int(i) for i in bpe.encode(text).ids]

    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    with torch.inference_mode(), autocast_ctx:
        for item in items:
            prompt_ids, target_ids = encode_probe_pair(
                str(item["prompt"]),
                str(item["target"]),
                encode_fn,
                max_seq=max_seq,
            )
            full_ids = prompt_ids + target_ids
            full_tensor = torch.tensor([full_ids], device=device, dtype=torch.long)
            logits = model(full_tensor)
            start = len(prompt_ids) - 1
            end = len(full_ids) - 1
            target_logits = logits[0, start:end].float()
            target_tensor = torch.tensor(target_ids, device=device, dtype=torch.long)
            nll_sum = float(
                F.cross_entropy(target_logits, target_tensor, reduction="sum").item()
            )

            gen_ids: list[int] = []
            cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            steps_left = min(max_new_tokens, max_seq - len(prompt_ids))
            for _ in range(steps_left):
                next_logits = model(cur)[0, -1]
                next_tok = int(torch.argmax(next_logits).item())
                gen_ids.append(next_tok)
                cur = torch.cat(
                    [cur, torch.tensor([[next_tok]], device=device, dtype=torch.long)],
                    dim=1,
                )
                decoded = bpe.decode(gen_ids)
                if "\n" in decoded and extract_probe_answer(decoded):
                    break

            pred = extract_probe_answer(bpe.decode(gen_ids))
            outcomes.append(
                {
                    "correct": pred == str(item["target"]).strip(),
                    "target_nll_sum": nll_sum,
                    "target_token_count": len(target_ids),
                }
            )

    wall_time_sec = round(time.perf_counter() - t0, 2)
    metrics = aggregate_probe_metrics(
        items, outcomes, max_shallow_depth=max_shallow_depth
    )
    return {
        "step": "orbit_phase1_depth_probes",
        "eval_only": True,
        "git_commit": _git_rev(REPO_ROOT),
        "variant": variant,
        "device": device,
        "device_name": device_name,
        "bf16": bool(bf16),
        "wall_time_sec": wall_time_sec,
        "inputs": {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "ckpt_step": ckpt_step,
            "probes": str(probes_path),
            "probes_sha256": _sha256_file(probes_path),
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha256": _sha256_file(tokenizer_path),
        },
        "config": {
            "vocab": vocab_size,
            "d_model": d_model,
            "d_ff": resolved_d_ff,
            "base_n_layers": n_layers,
            "effective_n_layers": model_cfg.n_layers_total,
            "loop_count": loop_count,
            "max_seq": max_seq,
            "max_new_tokens": max_new_tokens,
            "max_shallow_depth": max_shallow_depth,
            "probes_evaluated": len(items),
        },
        "evaluated_accounting": variant_accounting(model_cfg, variant),
        "matched_pairs": matched_pairs(base_cfg),
        "metrics": metrics,
        "note": (
            "Eval-only Suite v3 depth-probe read on Corpus-pretrained weights; "
            "no gradient updates on probes and no locked split touched."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--variant", required=True, choices=("B0", "B1", "O1", "O2", "O3")
    )
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=14)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--loop-count", type=int, default=6)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-shallow-depth", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_path = args.out or (_private_dir() / "orbit_probes" / f"{args.variant}.json")
    assert_not_locked_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = evaluate_checkpoint_on_probes(
        ckpt_path=args.ckpt,
        variant=args.variant,
        probes_path=args.probes,
        tokenizer_path=args.bpe_tokenizer,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        loop_count=args.loop_count,
        max_seq=args.max_seq,
        max_new_tokens=args.max_new_tokens,
        max_shallow_depth=args.max_shallow_depth,
        bf16=args.bf16,
        limit=args.limit,
    )
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {
        "variant": args.variant,
        "probes": result["config"]["probes_evaluated"],
        "overall": result["metrics"]["overall"],
        "shallow_in_dist": result["metrics"]["shallow_in_dist"],
        "deep_extrapolation": result["metrics"]["deep_extrapolation"],
        "wall_time_sec": result["wall_time_sec"],
    }
    print(f"Wrote {out_path}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
