#!/usr/bin/env python3
"""Orbit-Core 30M debug pilot trainer (B-owned code; A runs on free T4).

Trains one variant (B0/B1/O1/O2/O3) from scratch on a local text corpus with
a word-level vocab built from that corpus. Sandwich variants run one shared
core block ``loop_count`` times with input injection (the prelude output is
added back before every core execution); O2 samples the loop count per batch
during training. Logs held-out loss to a private JSON. This is the $0 pilot:
no 125M/350M spend is authorised by this script's existence.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.orbit_core import OrbitConfig, matched_pairs  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402


def build_vocab(texts: list[str], vocab_size: int) -> dict[str, int]:
    """Build a word-level vocab (unk=0, pad=1) from corpus texts."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(text.split())
    words = [word for word, _ in counts.most_common(vocab_size - 2)]
    return {"<unk>": 0, "<pad>": 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(word, 0) for word in text.split()]


def encode_with_tokenizer(text: str, tokenizer: Any) -> list[int]:
    """Encode corpus text line-by-line with a ``tokenizers``-style tokenizer."""
    ids: list[int] = []
    for line in text.splitlines():
        if line.strip():
            ids.extend(int(i) for i in tokenizer.encode(line).ids)
    return ids


def resolve_d_ff(d_model: int, d_ff: int | None = None) -> int:
    """Resolve MLP hidden width (default 4 * d_model when --d-ff is unset)."""
    return d_ff if d_ff is not None else 4 * d_model


def build_pilot_model(
    cfg: OrbitConfig, variant: str, *, use_checkpoint: bool = False
) -> Any:
    """Construct an Orbit-Core pilot LM with causal self-attention masking."""
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(
                cfg.d_model, cfg.n_heads, batch_first=True
            )
            self.ln1 = nn.LayerNorm(cfg.d_model)
            self.ln2 = nn.LayerNorm(cfg.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_ff),
                nn.GELU(),
                nn.Linear(cfg.d_ff, cfg.d_model),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            mask = nn.Transformer.generate_square_subsequent_mask(
                h.shape[1], device=h.device, dtype=h.dtype
            )
            a, _ = self.attn(
                h, h, h, need_weights=False, attn_mask=mask, is_causal=True
            )
            x = x + a
            return x + self.mlp(self.ln2(x))

    class OrbitLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
            self.pos = nn.Embedding(cfg.max_seq, cfg.d_model)
            # GPT-style small init; default N(0,1) embedding (tied to the
            # lm_head) otherwise makes step-1 logits/loss enormous.
            nn.init.normal_(self.embed.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)
            self.variant = variant
            if self.variant in ("B0", "B1"):
                self.blocks = nn.ModuleList(Block() for _ in range(cfg.n_layers_total))
            elif self.variant == "O3":
                self.core = Block()
                self.blocks = nn.ModuleList([self.core])
            else:
                n_other = cfg.n_layers_total - cfg.loop_count
                self.prelude = nn.ModuleList(
                    Block() for _ in range(max(1, n_other // 2))
                )
                self.coda = nn.ModuleList(
                    Block() for _ in range(max(0, n_other - len(self.prelude)))
                )
                self.core = Block()
            self.ln_f = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
            self.head.weight = self.embed.weight
            self.use_checkpoint = use_checkpoint

        def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                return grad_checkpoint(block, x, use_reentrant=False)
            return block(x)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(idx.shape[1], device=idx.device)
            x = self.embed(idx) + self.pos(pos)[None, :, :]
            if self.variant in ("B0", "B1"):
                for block in self.blocks:
                    x = self._run_block(block, x)
            elif self.variant == "O3":
                for _ in range(cfg.n_layers_total):
                    x = self._run_block(self.core, x)
            else:
                for block in self.prelude:
                    x = self._run_block(block, x)
                injected = x
                loops = cfg.loop_count
                if self.variant == "O2" and self.training:
                    loops = random.randint(1, cfg.loop_count)
                for _ in range(loops):
                    x = self._run_block(self.core, x + injected)
                for block in self.coda:
                    x = self._run_block(block, x)
            return self.head(self.ln_f(x))

    return OrbitLM()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="UTF-8 text file.")
    parser.add_argument(
        "--variant", default="B0", choices=("B0", "B1", "O1", "O2", "O3")
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--loop-count", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--heldout-frac", type=float, default=0.02)
    parser.add_argument(
        "--bpe-tokenizer",
        type=Path,
        default=None,
        help="Optional tokenizers JSON (e.g. 32k BPE). Default: word-level vocab.",
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Autocast forward in bfloat16 on CUDA."
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Recompute Block activations on backward to fit 125M inside 4 GB VRAM.",
    )
    parser.add_argument(
        "--adamw8bit",
        action="store_true",
        help="Use bitsandbytes AdamW8bit optimizer states on CUDA (~700 MiB saved at 125M).",
    )
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    text = args.corpus.read_text(encoding="utf-8", errors="ignore")
    if args.bpe_tokenizer is not None:
        from tokenizers import Tokenizer

        bpe = Tokenizer.from_file(str(args.bpe_tokenizer))
        tokens = encode_with_tokenizer(text, bpe)
        vocab_size = int(bpe.get_vocab_size())
        tokenizer_mode = f"bpe:{args.bpe_tokenizer.name}"
    else:
        vocab = build_vocab([text], args.vocab_size)
        tokens = encode(text, vocab)
        vocab_size = len(vocab)
        tokenizer_mode = "word"
    cfg = OrbitConfig(
        vocab=vocab_size,
        d_model=args.d_model,
        d_ff=resolve_d_ff(args.d_model, args.d_ff),
        n_layers_total=args.n_layers,
        max_seq=args.seq_len,
        loop_count=args.loop_count,
    )
    if len(tokens) < args.seq_len * 4:
        raise RuntimeError(f"corpus too small: {len(tokens)} tokens")
    split = int(len(tokens) * (1 - args.heldout_frac))
    train_tokens, held_tokens = tokens[:split], tokens[split:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"

    model = build_pilot_model(
        cfg, args.variant, use_checkpoint=args.grad_checkpoint
    ).to(device)
    if args.adamw8bit:
        import bitsandbytes as bnb  # type: ignore[import-untyped]

        if device != "cuda":
            raise RuntimeError("--adamw8bit requires a CUDA device")
        opt: Any = bnb.optim.AdamW8bit(model.parameters(), lr=args.learning_rate)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(toks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        starts = [
            random.randrange(0, len(toks) - args.seq_len - 1)
            for _ in range(args.batch_size)
        ]
        xs = torch.tensor([toks[s : s + args.seq_len] for s in starts], device=device)
        ys = torch.tensor(
            [toks[s + 1 : s + args.seq_len + 1] for s in starts], device=device
        )
        return xs, ys

    def autocast_ctx() -> Any:
        import contextlib

        if args.bf16 and device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def heldout_loss() -> float:
        model.eval()
        losses = []
        with torch.no_grad(), autocast_ctx():
            for _ in range(10):
                xs, ys = batch(held_tokens)
                losses.append(
                    F.cross_entropy(
                        model(xs).reshape(-1, cfg.vocab), ys.reshape(-1)
                    ).item()
                )
        model.train()
        return round(sum(losses) / len(losses), 4)

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    model.train()
    for step in range(1, args.steps + 1):
        xs, ys = batch(train_tokens)
        with autocast_ctx():
            loss = F.cross_entropy(model(xs).reshape(-1, cfg.vocab), ys.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            row = {
                "step": step,
                "train_loss": round(loss.item(), 4),
                "heldout_loss": heldout_loss(),
            }
            history.append(row)
            print(row, flush=True)

    wall_time_sec = round(time.perf_counter() - t0, 2)
    out_dir = _private_dir() / "orbit_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "step": "orbit_pilot_30m_debug",
        "git_commit": _git_rev(REPO_ROOT),
        "variant": args.variant,
        "device": device,
        "device_name": device_name,
        "wall_time_sec": wall_time_sec,
        "config": {
            "vocab": cfg.vocab,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "n_layers_total": cfg.n_layers_total,
            "loop_count": cfg.loop_count,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "seed": args.seed,
            "corpus_tokens": len(tokens),
            "train_tokens": len(train_tokens),
            "heldout_tokens": len(held_tokens),
            "tokenizer": tokenizer_mode,
            "bf16": bool(args.bf16),
            "grad_checkpoint": bool(args.grad_checkpoint),
            "adamw8bit": bool(args.adamw8bit),
        },
        "accounting": matched_pairs(cfg),
        "history": history,
        "final_heldout_loss": history[-1]["heldout_loss"] if history else None,
        "note": (
            "Debug pilot only; held-out loss on playground corpus slice. "
            "No 125M/350M claim follows. Estimates are not measurements."
        ),
    }
    out_path = out_dir / f"{args.variant}.json"
    out_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} final heldout {config['final_heldout_loss']}")


if __name__ == "__main__":
    main()
