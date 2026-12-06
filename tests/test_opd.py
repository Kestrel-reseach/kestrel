"""Hardware-free tests for the on-policy distillation helpers and runner."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kestrel.opd import (
    completion_token_logprobs,
    delta_opd_loss,
    opd_loss,
    select_hard_items,
    train_order,
)
from scripts.train_phase2_opd import CONTEXT_LENGTH, ROLLOUT_CAPS


class FakeTensor:
    """Minimal tensor double: only the ops the OPD helpers use."""

    def __init__(self, values: object) -> None:
        self.arr = np.asarray(values, dtype=float)
        self.shape = self.arr.shape

    def log_softmax(self, dim: int = -1) -> "FakeTensor":
        shifted = self.arr - np.max(self.arr, axis=dim, keepdims=True)
        return FakeTensor(
            shifted - np.log(np.exp(shifted).sum(axis=dim, keepdims=True))
        )

    def __getitem__(self, key: object) -> "FakeTensor":
        return FakeTensor(self.arr[key])

    def unsqueeze(self, dim: int) -> "FakeTensor":
        return FakeTensor(np.expand_dims(self.arr, axis=dim))

    def gather(self, dim: int, index: "FakeTensor") -> "FakeTensor":
        return FakeTensor(np.take_along_axis(self.arr, index.arr.astype(int), axis=dim))

    def squeeze(self) -> "FakeTensor":
        return FakeTensor(np.squeeze(self.arr))

    def detach(self) -> "FakeTensor":
        return self

    def float(self) -> "FakeTensor":
        return self

    def clamp(self, lo: float, hi: float) -> "FakeTensor":
        return FakeTensor(np.clip(self.arr, lo, hi))

    def mean(self) -> "FakeTensor":
        return FakeTensor(np.mean(self.arr))

    def item(self) -> float:
        return float(self.arr)

    def _other(self, other: object) -> np.ndarray:
        return other.arr if isinstance(other, FakeTensor) else np.asarray(other)

    def __sub__(self, other: object) -> "FakeTensor":
        return FakeTensor(self.arr - self._other(other))

    def __mul__(self, other: object) -> "FakeTensor":
        return FakeTensor(self.arr * self._other(other))

    def __neg__(self) -> "FakeTensor":
        return FakeTensor(-self.arr)


def test_completion_logprobs_align_with_next_token_prediction() -> None:
    rng = np.random.default_rng(7)
    logits = FakeTensor(rng.normal(size=(1, 6, 4)))
    ids = FakeTensor([[0, 1, 2, 3, 1, 2]])
    prompt_len = 2
    got = completion_token_logprobs(logits, ids, prompt_len)
    shift = logits.arr[0] - logits.arr[0].max(axis=-1, keepdims=True)
    log_probs = shift - np.log(np.exp(shift).sum(axis=-1, keepdims=True))
    expected = [log_probs[p - 1, int(ids.arr[0, p])] for p in range(prompt_len, 6)]
    np.testing.assert_allclose(got.arr, expected)


def test_completion_logprobs_rejects_bad_shapes() -> None:
    logits = FakeTensor(np.zeros((1, 5, 4)))
    ids = FakeTensor([[0, 1, 2]])
    with pytest.raises(ValueError):
        completion_token_logprobs(logits, ids, 3)
    with pytest.raises(ValueError):
        completion_token_logprobs(FakeTensor(np.zeros((2, 5, 4))), ids, 1)


def test_opd_loss_reward_sign_and_value() -> None:
    student = FakeTensor([-2.0, -3.0])
    teacher = FakeTensor([-1.0, -4.0])
    # rewards = [-1, +1]; loss = sum(reward * student_logprob) / 2 = (2 - 3) / 2
    loss = opd_loss(student, teacher)
    assert math.isclose(loss.item(), -0.5, rel_tol=1e-12)
    with pytest.raises(ValueError):
        opd_loss(student, FakeTensor([-1.0]))


def test_train_order_is_deterministic_and_cycles() -> None:
    first = train_order(7, 20, 20260102)
    assert first == train_order(7, 20, 20260102)
    assert len(first) == 20
    assert len(set(first[:7])) == 7
    assert first[7:] == first[:13]
    assert train_order(0, 5, 1) == []


def test_rollout_caps_fit_context() -> None:
    assert set(ROLLOUT_CAPS) == {"math", "science_mcq", "knowledge_mcq", "code"}
    assert all(0 < cap < CONTEXT_LENGTH for cap in ROLLOUT_CAPS.values())


def test_runner_imports_with_competing_scripts_package(tmp_path: Path) -> None:
    foreign_scripts = tmp_path / "scripts"
    foreign_scripts.mkdir()
    (foreign_scripts / "__init__.py").write_text("", encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "train_phase2_opd.py"), "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--teacher-id" in proc.stdout


def test_delta_opd_loss_uses_policy_shift_and_clamp() -> None:
    student = FakeTensor([-2.0])
    post = FakeTensor([-1.0])
    pre = FakeTensor([-3.0])
    assert math.isclose(delta_opd_loss(student, post, pre).item(), 4.0)
    assert math.isclose(delta_opd_loss(student, post, pre, clamp=1.0).item(), 2.0)
    with pytest.raises(ValueError):
        delta_opd_loss(student, post, FakeTensor([-1.0, -2.0]))


def test_select_hard_items_excludes_certain_and_impossible() -> None:
    rates = [0.0, 0.25, 1.0, 0.5, 0.75, 0.0]
    chosen = select_hard_items(rates, 3, 20260102)
    assert set(chosen) <= {1, 3, 4}
    assert chosen == select_hard_items(rates, 3, 20260102)
    assert select_hard_items(rates, 0, 1) == []


def test_delta_opd_loss_is_built_outside_no_grad() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    lines = (repo_root / "scripts" / "train_delta_opd.py").read_text().splitlines()
    loss_idx = next(
        i for i, line in enumerate(lines) if "loss = delta_opd_loss" in line
    )
    no_grad_idx = max(
        i for i, line in enumerate(lines[:loss_idx]) if "with torch.no_grad():" in line
    )
    no_grad_indent = len(lines[no_grad_idx]) - len(lines[no_grad_idx].lstrip())
    between = [line for line in lines[no_grad_idx + 1 : loss_idx] if line.strip()]
    assert any(
        len(line) - len(line.lstrip()) <= no_grad_indent for line in between
    ), "loss must be outside the no_grad block"


def test_logprob_helper_slices_before_float_logsoftmax() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    lines = (repo_root / "kestrel" / "opd.py").read_text().splitlines()
    slice_idx = next(i for i, line in enumerate(lines) if "selected = logits[" in line)
    softmax_idx = next(
        i for i, line in enumerate(lines) if ".float().log_softmax" in line
    )
    assert slice_idx < softmax_idx
