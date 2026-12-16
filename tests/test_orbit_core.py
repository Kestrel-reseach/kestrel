"""Hardware-free tests for Orbit pilot accounting."""

from __future__ import annotations

from pathlib import Path

import pytest

from kestrel.orbit_core import (
    OrbitConfig,
    b1_plain_layers,
    block_params,
    matched_pairs,
    sandwich_unique_blocks,
    variant_accounting,
)


def test_plain_variants_match_on_params_and_flops() -> None:
    cfg = OrbitConfig()
    rows = matched_pairs(cfg)
    assert rows["B0"] == rows["B1"]


def test_sandwich_cuts_unique_params_at_matched_flops() -> None:
    cfg = OrbitConfig(n_layers_total=8, loop_count=3)
    rows = matched_pairs(cfg)
    # Same executed blocks => same FLOPs/token; fewer unique blocks => fewer params.
    assert rows["O1"]["flops_per_token"] == rows["B0"]["flops_per_token"]
    assert rows["O1"]["unique_params"] < rows["B0"]["unique_params"]
    assert rows["O1"]["unique_blocks"] == 6
    assert rows["O3"]["unique_blocks"] == 1


def test_accounting_scales_with_loops() -> None:
    cfg = OrbitConfig()
    fewer = variant_accounting(cfg, "O1")["unique_params"]
    cfg_many_loops = OrbitConfig(loop_count=6)
    more_loops = variant_accounting(cfg_many_loops, "O1")["unique_params"]
    assert more_loops < fewer
    assert block_params(cfg) > 0


def test_invalid_variant_and_loops_raise() -> None:
    cfg = OrbitConfig()
    with pytest.raises(ValueError, match="unknown variant"):
        variant_accounting(cfg, "X9")
    with pytest.raises(ValueError, match="loop_count"):
        variant_accounting(OrbitConfig(n_layers_total=2, loop_count=3), "O1")


def test_pilot_script_uses_causal_attention_mask() -> None:
    source = (
        Path(__file__).resolve().parent.parent / "scripts" / "train_orbit_pilot.py"
    ).read_text(encoding="utf-8")
    assert "is_causal=True" in source
    assert "attn_mask=" in source


def test_pilot_model_has_zero_future_token_leakage() -> None:
    torch = pytest.importorskip("torch")
    from scripts.train_orbit_pilot import build_pilot_model

    cfg = OrbitConfig(
        vocab=32,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=8,
        loop_count=2,
    )
    x1 = torch.randint(0, cfg.vocab, (1, 8))
    x2 = x1.clone()
    x2[0, 1] = (x2[0, 1] + 1) % cfg.vocab
    for variant in ("B0", "O1", "O2", "O3"):
        model = build_pilot_model(cfg, variant)
        model.eval()
        with torch.no_grad():
            diff = (model(x1)[0, 0] - model(x2)[0, 0]).abs().max().item()
        assert diff == 0.0, f"{variant} leaked future token into position 0: {diff}"


def test_b1_plain_layers_match_sandwich_unique_params() -> None:
    cfg = OrbitConfig(
        vocab=32768,
        d_model=768,
        n_layers_total=12,
        n_heads=12,
        d_ff=3072,
        max_seq=512,
        loop_count=6,
    )
    assert sandwich_unique_blocks(cfg) == 7
    layers = b1_plain_layers(cfg)
    assert layers == 7
    o2 = variant_accounting(cfg, "O2")["unique_params"]
    block = block_params(cfg)
    embed = cfg.vocab * cfg.d_model + cfg.max_seq * cfg.d_model
    assert embed + layers * block == o2


def test_scale_preview_d_ff_matches_42m_accounting() -> None:
    from scripts.train_orbit_pilot import resolve_d_ff

    assert resolve_d_ff(256) == 1024
    assert resolve_d_ff(512) == 2048
    assert resolve_d_ff(512, 1536) == 1536
    cfg = OrbitConfig(
        vocab=8192,
        d_model=512,
        d_ff=resolve_d_ff(512),
        n_layers_total=12,
        max_seq=128,
        loop_count=4,
    )
    rows = matched_pairs(cfg)
    assert rows["B0"]["unique_params"] == 42033152
    assert rows["O2"]["unique_params"] == 32589824
    assert rows["B0"]["flops_per_token"] == 84066304
    assert rows["O2"]["flops_per_token"] == 84066304
    assert b1_plain_layers(cfg) == 9


def test_encode_with_tokenizer_uses_line_chunks() -> None:
    from scripts.train_orbit_pilot import encode_with_tokenizer

    class _FakeEncoding:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _FakeTokenizer:
        def encode(self, line: str) -> _FakeEncoding:
            return _FakeEncoding([len(word) for word in line.split()])

    assert encode_with_tokenizer("a bb\nccc", _FakeTokenizer()) == [1, 2, 3]


def test_pilot_model_grad_checkpoint_matches_outputs() -> None:
    torch = pytest.importorskip("torch")
    from scripts.train_orbit_pilot import build_pilot_model

    cfg = OrbitConfig(
        vocab=32,
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=8,
        loop_count=2,
    )
    x = torch.randint(0, cfg.vocab, (2, 6))
    torch.manual_seed(7)
    plain = build_pilot_model(cfg, "O1", use_checkpoint=False)
    torch.manual_seed(7)
    ckpt = build_pilot_model(cfg, "O1", use_checkpoint=True)
    plain.train()
    ckpt.train()
    out_plain = plain(x)
    out_ckpt = ckpt(x)
    assert torch.allclose(out_plain, out_ckpt)
    out_ckpt.sum().backward()
    assert ckpt.core.ln1.weight.grad is not None


def test_pilot_script_adamw8bit_guard() -> None:
    source = (
        Path(__file__).resolve().parent.parent / "scripts" / "train_orbit_pilot.py"
    ).read_text(encoding="utf-8")
    assert "--grad-checkpoint" in source
    assert "--adamw8bit" in source
    assert "AdamW8bit" in source
    assert "requires a CUDA device" in source
