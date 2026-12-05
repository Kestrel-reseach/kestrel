"""Hardware-free tests for the paired evaluation helpers and runner."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from kestrel.paired_eval import (
    interleave_items,
    paired_bootstrap_ci,
    paired_se_pp,
    summarize_arm,
)


def test_interleave_items_is_deterministic_and_complete() -> None:
    pairs = interleave_items(5, 2, 20260102)
    assert pairs == interleave_items(5, 2, 20260102)
    assert len(pairs) == 10
    assert sorted({item for item, _ in pairs}) == list(range(5))
    assert sum(1 for _, arm in pairs if arm == 0) == 5
    assert sum(1 for _, arm in pairs if arm == 1) == 5
    assert interleave_items(0, 2, 1) == []


def test_paired_bootstrap_ci_covers_mean() -> None:
    diffs = [0.01] * 40 + [-0.01] * 40
    low, high = paired_bootstrap_ci(diffs, n_boot=2000, seed=7)
    assert low < 0.0 < high
    assert -2.0 < low < 0.0 < high < 2.0  # percentage points, not fractions
    assert low == paired_bootstrap_ci(diffs, n_boot=2000, seed=7)[0]


def test_paired_se_pp_scales_with_sample_size() -> None:
    diffs = [1.0, 0.0, -1.0, 0.0]
    assert paired_se_pp(diffs) > paired_se_pp(diffs * 4)


def test_summarize_arm_is_aggregate_only() -> None:
    records = [
        {
            "correct": True,
            "net_energy_joules": 10.0,
            "wall_time_ms": 100.0,
            "tokens_generated": 5,
            "truncated": False,
        },
        {
            "correct": False,
            "net_energy_joules": 4.0,
            "wall_time_ms": 200.0,
            "tokens_generated": 8,
            "truncated": True,
        },
    ]
    summary = summarize_arm(records)
    assert summary["accuracy_pct"] == 50.0
    assert summary["net_energy_joules"] == 14.0
    assert summary["net_joules_per_correct"] == 14.0
    assert summary["tokens_generated"] == 13
    assert summary["truncated"] == 1


def test_runners_import_with_competing_scripts_package(tmp_path: Path) -> None:
    foreign_scripts = tmp_path / "scripts"
    foreign_scripts.mkdir()
    (foreign_scripts / "__init__.py").write_text("", encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    for script, flag in (
        ("eval_delta_opd.py", "--adapter-b"),
        ("train_delta_opd.py", "--post-teacher-id"),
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
