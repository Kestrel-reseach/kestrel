#!/usr/bin/env python3
"""Train a tiny looped-core toy from scratch on synthetic arithmetic.

Hardware-free here; A runs on a free T4. Each seed is independent. No pretrained
weights, no locked or validation data, no product-path claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kestrel.looped_toy.core import ToyConfig, make_synthetic_pairs  # noqa: E402
from scripts.run_phase1_validation import _git_rev, _private_dir  # noqa: E402


def build_model(config: ToyConfig) -> tuple[object, object]:
    """Build the toy model; imports torch lazily so --help works without it."""
    import torch

    class ToyCore(torch.nn.Module):
        def __init__(self, cfg: ToyConfig) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(cfg.vocab, cfg.width)
            self.prelude = torch.nn.Linear(cfg.width, cfg.hidden)
            self.loop = torch.nn.Linear(cfg.hidden, cfg.hidden)
            self.inject = torch.nn.Linear(cfg.width, cfg.hidden)
            self.coda = torch.nn.Linear(cfg.hidden, cfg.vocab)

        def forward(self, a: object, b: object, loops: int) -> object:
            import torch as th

            x = th.relu(self.prelude(self.embed(a) + self.embed(b)))
            for _ in range(loops):
                x = th.relu(self.loop(x) + self.inject(self.embed(a)))
            return self.coda(x)

    return ToyCore(config), torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--items", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    config = ToyConfig(loops=args.loops)
    model, torch = build_model(config)
    torch.manual_seed(args.seed)
    train = make_synthetic_pairs(args.items, args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    a_tensor = torch.tensor([x[0] for x in train])
    b_tensor = torch.tensor([x[1] for x in train])
    targets = torch.tensor([x[2] for x in train])
    for step in range(1, args.steps + 1):
        logits = model(a_tensor, b_tensor, args.loops)
        loss = loss_fn(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == 1:
            print(
                f"[looped toy seed={args.seed}] {step}/{args.steps} loss={loss.item():.4f}",
                flush=True,
            )

    out_dir = args.out_dir or (_private_dir() / "looped_toy" / str(args.seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "git_commit": _git_rev(REPO_ROOT),
                "seed": args.seed,
                "steps": args.steps,
                "items": args.items,
                "loops": args.loops,
                "learning_rate": args.learning_rate,
                "config": config.__dict__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
