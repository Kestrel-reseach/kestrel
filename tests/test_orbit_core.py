"""Hardware-free tests for Orbit pilot accounting."""

from __future__ import annotations

import pytest

from kestrel.orbit_core import (
    OrbitConfig,
    block_params,
    matched_pairs,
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
