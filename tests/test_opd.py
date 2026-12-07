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


def test_completion_logprobs_accepts_presliced_logits() -> None:
    rng = np.random.default_rng(11)
    full_logits = FakeTensor(rng.normal(size=(1, 6, 4)))
    ids = FakeTensor([[0, 1, 2, 3, 1, 2]])
    prompt_len = 2
    expected = completion_token_logprobs(full_logits, ids, prompt_len)
    # logits_to_keep = count + 1 keeps positions [prompt_len - 1 : L].
    presliced = FakeTensor(full_logits.arr[:, prompt_len - 1 :, :])
    got = completion_token_logprobs(presliced, ids, prompt_len)
    np.testing.assert_allclose(got.arr, expected.arr)
    with pytest.raises(ValueError):
        completion_token_logprobs(
            FakeTensor(full_logits.arr[:, prompt_len:, :]), ids, prompt_len
        )


def test_probe_pass_rates_batches_by_group_and_restores_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from scripts.train_delta_opd import probe_pass_rates

    class _FakeEnc:
        def __init__(self, rows: list[list[int]]) -> None:
            self.input_ids = np.asarray(rows, dtype=int)
            self._data = {"input_ids": self.input_ids}

        def to(self, _device: object) -> "_FakeEnc":
            return self

        def keys(self):
            return self._data.keys()

        def __getitem__(self, key: str) -> object:
            return self._data[key]

    class _FakeTokenizer:
        eos_token_id = 99
        pad_token_id = 0
        padding_side = "right"

        def __call__(
            self, prompts: list[str], *, return_tensors: str, padding: bool
        ) -> _FakeEnc:
            assert return_tensors == "pt"
            assert padding is True
            assert self.padding_side == "left"
            widths = [len(p.split()) for p in prompts]
            max_w = max(widths)
            rows = [
                [0] * (max_w - len(p.split()))
                + [ord(p.split()[-1][0])] * len(p.split())
                for p in prompts
            ]
            return _FakeEnc(rows)

        def decode(self, tokens: np.ndarray, *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            return "".join(chr(int(t)) for t in tokens if int(t) > 0)

    calls: list[dict[str, object]] = []

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs: object) -> np.ndarray:
            calls.append(kwargs)
            input_ids = kwargs["input_ids"]
            assert isinstance(input_ids, np.ndarray)
            n_rep = int(kwargs["num_return_sequences"])  # type: ignore[arg-type]
            out_rows: list[list[int]] = []
            for row in input_ids:
                tag = int(row[-1])
                for s_idx in range(n_rep):
                    # 'B' succeeds on both samples; 'A' succeeds only on sample 1; 'C' fails both.
                    verdict = (
                        ord("Y")
                        if (tag == ord("B") or (tag == ord("A") and s_idx == 1))
                        else ord("N")
                    )
                    out_rows.append(list(row) + [verdict])
            return np.asarray(out_rows, dtype=int)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    monkeypatch.setitem(sys.modules, "evaluation", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "evaluation.prompts",
        SimpleNamespace(
            format_prompt_for_model=lambda item, *, tokenizer: (
                item["prompt"],
                None,
                None,
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "evaluation.extractors",
        SimpleNamespace(
            extract_answer_for_group=lambda item, text: (text, text == "Y")
        ),
    )

    tok = _FakeTokenizer()
    items = [
        {"group": "math", "prompt": "solve A"},
        {"group": "knowledge_mcq", "prompt": "pick a mcq C"},
        {"group": "math", "prompt": "short B"},
        {"group": "science_mcq", "prompt": "sci A"},
    ]
    rates = probe_pass_rates(
        items, _FakeModel(), tok, samples=2, seed=20260102, batch_size=2
    )
    assert tok.padding_side == "right"
    # math[0] ('A'): [N, Y] -> 0.5; knowledge_mcq[1] ('C'): [N, N] -> 0.0;
    # math[2] ('B'): [Y, Y] -> 1.0; science_mcq[3] ('A'): [N, Y] -> 0.5
    assert rates == [0.5, 0.0, 1.0, 0.5]
    assert (
        len(calls) == 3
    )  # 1 math batch of 2, 1 knowledge_mcq batch, 1 science_mcq batch
    assert all(c["num_return_sequences"] == 2 for c in calls)
    mcq_calls = [c for c in calls if "eos_token_id" in c]
    assert len(mcq_calls) == 2
    assert mcq_calls[0]["eos_token_id"] == [99, 198, 271]


def test_delta_opd_memory_and_probe_ordering() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "scripts" / "train_delta_opd.py").read_text()
    assert source.index("rates = probe_pass_rates(") < source.index(
        "post_teacher = load_frozen("
    )
    assert "enable_input_require_grads()" in source
    assert "gradient_checkpointing_enable(" in source
    assert source.count("logits_to_keep=") >= 3
    assert "del student_logits" in source
    assert "dtype=torch.float16" in source
