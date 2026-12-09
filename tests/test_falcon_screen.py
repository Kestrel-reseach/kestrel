"""Hardware-free tests for the Falcon-H1 A/B/A screen helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from kestrel.falcon_screen import (
    ARM_NAMES,
    arm_summary,
    curve_prompt_token_cap,
    drift_check,
    interleave_aba,
    paired_vs_baseline,
    strip_leading_bos,
)


def _records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for item_id in ("m1", "m2", "m3"):
        for arm, correct in zip(ARM_NAMES, (True, True, True)):
            records.append(
                {
                    "item_id": item_id,
                    "group": "math",
                    "arm": arm,
                    "correct": correct,
                    "net_energy_joules": 10.0,
                    "wall_time_ms": 100.0,
                    "tokens_generated": 5,
                    "truncated": False,
                }
            )
    return records


def test_interleave_aba_is_deterministic_and_balanced() -> None:
    pairs = interleave_aba(4, 20260102)
    assert pairs == interleave_aba(4, 20260102)
    assert len(pairs) == 12
    assert [arm for _, arm in pairs[:3]] == [0, 1, 2]
    assert sum(1 for _, arm in pairs if arm == 1) == 4
    assert interleave_aba(0, 1) == []


def test_paired_and_drift_are_zero_for_identical_arms() -> None:
    records = _records()
    paired = paired_vs_baseline(records)
    assert paired["delta_pp"] == 0.0
    assert paired["ci_pp"] == [0.0, 0.0]
    assert paired["pairs"] == 3
    assert drift_check(records)["drift_pp"] == 0.0
    assert set(arm_summary(records)) == set(ARM_NAMES)


def test_paired_detects_candidate_gain() -> None:
    records = _records()
    for rec in records:
        if rec["arm"] == ARM_NAMES[1]:
            rec["correct"] = False
    assert paired_vs_baseline(records)["delta_pp"] == -100.0


def test_runner_imports_with_competing_scripts_package(tmp_path: Path) -> None:
    foreign = tmp_path / "scripts"
    foreign.mkdir()
    (foreign / "__init__.py").write_text("", encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_falcon_screen.py"), "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--candidate-gguf" in proc.stdout


def test_strip_leading_bos_avoids_duplicate_bos() -> None:
    assert (
        strip_leading_bos("<|begin_of_text|><|im_start|>user\nhi", "<|begin_of_text|>")
        == "<|im_start|>user\nhi"
    )
    assert strip_leading_bos("<|im_start|>user\nhi", None) == "<|im_start|>user\nhi"
    assert (
        strip_leading_bos("<|im_start|>user\nhi", "<|begin_of_text|>")
        == "<|im_start|>user\nhi"
    )


def test_curve_prompt_token_cap_fits_context_window() -> None:
    assert curve_prompt_token_cap(512, 2048) == 512
    assert curve_prompt_token_cap(1024, 2048) == 1024
    assert curve_prompt_token_cap(2048, 2048) == 2046
