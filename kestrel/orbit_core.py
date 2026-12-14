"""Hardware-free accounting helpers for the Orbit-Core 30M pilot.

Variants (one change each): B0 plain hybrid at matched FLOPs, B1 plain
hybrid at matched unique parameters, O1 sandwich block with fixed loop
count, O2 sandwich with randomised depth in training, O3 full-stack loop
ablation. Accounting here is exact integer arithmetic over a simple
transformer-block parameter/FLOP model so matched controls can be verified
without torch.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrbitConfig:
    """Small hybrid LM config for the debug pilot."""

    vocab: int = 8192
    d_model: int = 256
    n_layers_total: int = 8
    n_heads: int = 4
    d_ff: int = 1024
    max_seq: int = 256
    loop_count: int = 3


def block_params(cfg: OrbitConfig) -> int:
    """Parameters in one transformer block (attention + MLP + norms, approx)."""
    d = cfg.d_model
    attn = 4 * d * d  # qkv + out projections
    mlp = 2 * d * cfg.d_ff
    norms = 4 * d
    return attn + mlp + norms


def block_flops_per_token(cfg: OrbitConfig) -> int:
    """Forward FLOPs per token for one block execution (2 * params, approx)."""
    return 2 * block_params(cfg)


def embedding_params(cfg: OrbitConfig) -> int:
    """Token embedding (+ positional) parameters; lm_head tied in the pilot."""
    return cfg.vocab * cfg.d_model + cfg.max_seq * cfg.d_model


def sandwich_unique_blocks(cfg: OrbitConfig) -> int:
    """Unique blocks in a sandwich variant (prelude + shared core + coda)."""
    if cfg.loop_count > cfg.n_layers_total:
        raise ValueError("loop_count cannot exceed total layers")
    return 1 + (cfg.n_layers_total - cfg.loop_count)


def b1_plain_layers(cfg: OrbitConfig) -> int:
    """Plain-stack layer count whose unique params match the sandwich O2.

    B1 is a plain hybrid with exactly as many unique blocks as the sandwich
    core has unique blocks, so G-O1 compares at matched unique parameters
    (embeddings identical). Executed blocks/FLOPs then differ by design and
    are covered by the B0 matched-FLOPs control.
    """
    return sandwich_unique_blocks(cfg)


def variant_accounting(cfg: OrbitConfig, variant: str) -> dict[str, int]:
    """Return unique params and effective FLOPs/token for a pilot variant.

    B0/B1: plain stack of ``n_layers_total`` unique blocks, executed once.
    O1/O2: 1 prelude + 1 shared core block looped ``loop_count`` times with
    input injection + coda layers filling the rest; unique blocks are fewer,
    executed blocks equal ``n_layers_total`` for O1 at loop_count
    prelude/coda split of (total - loops) unique non-core blocks.
    O3: every block is the shared core (full-stack ablation).
    """
    block_p = block_params(cfg)
    block_f = block_flops_per_token(cfg)
    embed = embedding_params(cfg)
    total = cfg.n_layers_total
    if variant in ("B0", "B1"):
        unique_blocks = total
        executed_blocks = total
    elif variant in ("O1", "O2"):
        if cfg.loop_count > total:
            raise ValueError("loop_count cannot exceed total layers")
        unique_blocks = 1 + (total - cfg.loop_count)  # prelude/coda + shared core
        executed_blocks = total
    elif variant == "O3":
        unique_blocks = 1
        executed_blocks = total
    else:
        raise ValueError(f"unknown variant: {variant}")
    return {
        "unique_params": embed + unique_blocks * block_p,
        "flops_per_token": 2 * embed + executed_blocks * block_f,
        "unique_blocks": unique_blocks,
        "executed_blocks": executed_blocks,
    }


def matched_pairs(cfg: OrbitConfig) -> dict[str, dict[str, int]]:
    """Accounting for all pilot variants under one config."""
    return {v: variant_accounting(cfg, v) for v in ("B0", "B1", "O1", "O2", "O3")}
