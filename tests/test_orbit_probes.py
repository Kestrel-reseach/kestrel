"""Tests for Suite v3 eval-only Orbit depth-probe helpers and runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kestrel.orbit_core import OrbitConfig
from kestrel.orbit_probes import (
    aggregate_probe_metrics,
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
    resolve_variant_eval_config,
)


def test_assert_not_locked_path_fails_closed() -> None:
    with pytest.raises(ValueError, match="locked"):
        assert_not_locked_path(Path("suite_v3/locked.jsonl"))
    with pytest.raises(ValueError, match="locked"):
        assert_not_locked_path(Path("suite/locked_test/items.jsonl"))
    assert_not_locked_path(Path("suite_v3/probes.jsonl"))


def test_extract_probe_answer_handles_edge_cases() -> None:
    assert extract_probe_answer(" 42\n99") == "42"
    assert extract_probe_answer("Answer: -17 remaining") == "-17"
    assert extract_probe_answer("42.") == "42"
    assert extract_probe_answer("0") == "0"
    assert extract_probe_answer("") == ""
    assert extract_probe_answer("no number here") == ""


def test_extract_probe_answer_rejects_glued_and_noisy_tokens() -> None:
    # Real Option A raw-output false positives and non-integer tokens.
    assert extract_probe_answer("x5 = x5 = x5 = x5 = ") == ""
    assert extract_probe_answer("x9") == ""
    assert extract_probe_answer("x2") == ""
    assert extract_probe_answer("18-30-30, and then r") == ""
    assert extract_probe_answer("5,000,000,000,000,00") == ""
    assert extract_probe_answer("A = x0") == ""
    assert extract_probe_answer("42.5") == ""
    assert extract_probe_answer("36a") == ""
    assert extract_probe_answer("1,000") == ""
    assert extract_probe_answer("foo12bar") == ""
    # Real equation/expression leaks observed in 100M/P1 raw probe outputs.
    assert extract_probe_answer("x10 = x5 + 10") == ""
    assert extract_probe_answer("x2 = x1 + 0") == ""
    assert extract_probe_answer("x1 = x1 - 5") == ""
    assert extract_probe_answer("(x1 = x10 - 5") == ""
    assert extract_probe_answer("15) % 0") == ""
    assert extract_probe_answer("((19 * 10) % 97 + 19) %") == ""
    assert extract_probe_answer("((((1 - 1) % 97 + 15") == ""
    assert extract_probe_answer("The x2 is x2 + 5") == ""
    assert extract_probe_answer("The x7 + 5") == ""
    assert extract_probe_answer("The x9 + 4") == ""


def test_encode_probe_pair_alignment_fallback_and_max_seq() -> None:
    def char_encode(text: str) -> list[int]:
        return [ord(ch) for ch in text]

    prompt_ids, target_ids = encode_probe_pair(
        "Compute 1+1:", "2", char_encode, max_seq=32
    )
    assert prompt_ids == [ord(c) for c in "Compute 1+1:"]
    assert target_ids == [ord(" "), ord("2")]

    # Mismatched prefix falls back to encoding " " + target cleanly.
    def boundary_encode(text: str) -> list[int]:
        if text == "Compute: 7":
            return [999, 7]
        if text == "Compute:":
            return [1, 2]
        return [10, 7]

    p2, t2 = encode_probe_pair("Compute:", "7", boundary_encode, max_seq=10)
    assert p2 == [1, 2]
    assert t2 == [10, 7]

    with pytest.raises(ValueError, match="max_seq"):
        encode_probe_pair("Compute 1+1:", "2", char_encode, max_seq=5)


def test_load_probe_items_validates_schema(tmp_path: Path) -> None:
    good = tmp_path / "probes.jsonl"
    good.write_text(
        json.dumps(
            {
                "probe_type": "modular_chain",
                "depth": 2,
                "prompt": "Compute 2. Answer:",
                "target": "2",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_probe_items(good)
    assert len(loaded) == 1
    assert loaded[0]["depth"] == 2

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"depth": 2}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="probe_type"):
        load_probe_items(bad)


def test_aggregate_probe_metrics_computes_exact_weighted_loss() -> None:
    items = [
        {"probe_type": "modular_chain", "depth": 2},
        {"probe_type": "bracket_depth", "depth": 8},
        {"probe_type": "bracket_depth", "depth": 8},
    ]
    outcomes = [
        {"correct": True, "target_nll_sum": 1.0, "target_token_count": 2},
        {"correct": False, "target_nll_sum": 5.0, "target_token_count": 2},
        {"correct": True, "target_nll_sum": 6.0, "target_token_count": 4},
    ]
    agg = aggregate_probe_metrics(items, outcomes, max_shallow_depth=4)
    assert agg["overall"] == {
        "items": 3,
        "correct": 2,
        "accuracy_pct": 66.67,
        "target_tokens": 8,
        "mean_target_loss": 1.5,
    }
    assert agg["shallow_in_dist"]["accuracy_pct"] == 100.0
    assert agg["deep_extrapolation"]["accuracy_pct"] == 50.0
    assert agg["by_depth"]["8"]["mean_target_loss"] == 1.8333
    assert agg["by_type"]["modular_chain"]["accuracy_pct"] == 100.0


def test_resolve_variant_eval_config_adjusts_b1_layers() -> None:
    base = OrbitConfig(vocab=100, d_model=16, n_layers_total=14, loop_count=6)
    b1_cfg = resolve_variant_eval_config(base, "B1")
    o2_cfg = resolve_variant_eval_config(base, "O2")
    assert b1_cfg.n_layers_total == 9
    assert o2_cfg.n_layers_total == 14


def test_evaluate_checkpoint_on_probes_end_to_end_cpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from scripts.eval_orbit_probes import evaluate_checkpoint_on_probes
    from scripts.train_orbit_pilot import build_pilot_model

    vocab = {
        "<unk>": 0,
        "Compute": 1,
        "Answer:": 2,
        "42": 3,
        "7": 4,
        "x0": 5,
        "=": 6,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    probes_path = tmp_path / "probes.jsonl"
    rows = [
        {
            "probe_type": "modular_chain",
            "depth": 2,
            "prompt": "Compute Answer:",
            "target": "42",
        },
        {
            "probe_type": "variable_binding",
            "depth": 8,
            "prompt": "x0 = 7",
            "target": "7",
        },
    ]
    probes_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    base_cfg = OrbitConfig(
        vocab=len(vocab),
        d_model=16,
        n_layers_total=4,
        n_heads=2,
        d_ff=32,
        max_seq=16,
        loop_count=2,
    )
    for variant in ("B1", "O2"):
        eff_cfg = resolve_variant_eval_config(base_cfg, variant)
        model = build_pilot_model(eff_cfg, variant)
        ckpt_path = tmp_path / f"{variant}.pt"
        torch.save({"step": 10, "model": model.state_dict()}, ckpt_path)

        res = evaluate_checkpoint_on_probes(
            ckpt_path=ckpt_path,
            variant=variant,
            probes_path=probes_path,
            tokenizer_path=tok_path,
            d_model=16,
            d_ff=32,
            n_layers=4,
            n_heads=2,
            loop_count=2,
            max_seq=16,
            max_new_tokens=3,
        )
        assert res["eval_only"] is True
        assert res["config"]["probes_evaluated"] == 2
        assert set(res["metrics"]["by_depth"].keys()) == {"2", "8"}
        serialized = json.dumps(res)
        assert "Compute Answer:" not in serialized
        assert "x0 = 7" not in serialized
