"""Hardware-free tests for the looped-core toy helpers and runners."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from kestrel.looped_toy.core import (
    ToyConfig,
    choose_depth,
    correctness,
    dense_width_for_matched_flops,
    loop_flops,
    make_synthetic_pairs,
)


def test_loop_flops_scales_with_loops() -> None:
    cfg = ToyConfig()
    assert loop_flops(cfg, 2) == loop_flops(cfg, 1) + 2 * (
        cfg.width * cfg.hidden + cfg.hidden * cfg.hidden
    )
    assert loop_flops(ToyConfig(loops=3), 3) > loop_flops(cfg, 1)


def test_matched_dense_width_is_positive() -> None:
    cfg = ToyConfig(loops=2)
    width = dense_width_for_matched_flops(cfg, 2)
    assert width > 0
    assert 2 * 2 * (width * width + width * cfg.vocab) >= loop_flops(cfg, 2)


def test_choose_depth_and_correctness() -> None:
    assert choose_depth(0.9, 0.5, 4) == 1
    assert choose_depth(0.1, 0.5, 4) == 4
    assert correctness([0.1, 0.8, 0.1], 1)
    assert not correctness([0.8, 0.1, 0.1], 1)


def test_synthetic_pairs_are_deterministic_and_in_range() -> None:
    a = make_synthetic_pairs(50, 7)
    assert a == make_synthetic_pairs(50, 7)
    assert all(0 <= x <= 9 and 0 <= y <= 9 and z == (x + y) % 10 for x, y, z in a)


def test_runners_import_with_competing_scripts_package(tmp_path: Path) -> None:
    foreign = tmp_path / "scripts"
    foreign.mkdir()
    (foreign / "__init__.py").write_text("", encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    for script, flag in (
        ("train_looped_toy.py", "--learning-rate"),
        ("eval_looped_toy.py", "--threshold"),
    ):
        proc = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / script), "--help"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert flag in proc.stdout
