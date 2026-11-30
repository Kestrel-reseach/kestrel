"""Hardware-free tests for the Phase 2 code-constraint experiment."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from kestrel.code_constraints import compile_preflight
from scripts.run_phase2_code_constraints import (
    code_prefill,
    full_completion,
    score_code,
)


def _extract_code(raw: str, entry_point: str | None) -> str:
    return raw.strip()


def test_code_prefill_adds_signature_only_when_prompt_has_no_stub() -> None:
    public = {
        "prompt": "Write a function to add two numbers.",
        "metadata": {"entry_point": "add_numbers"},
    }
    synthetic = {
        "prompt": "def add_numbers(a, b):\n    pass\n",
        "metadata": {"entry_point": "add_numbers"},
    }
    assert code_prefill(public) == "```python\ndef add_numbers("
    assert code_prefill(synthetic) == "```python\n"


def test_compile_preflight_parses_public_code() -> None:
    item = {
        "prompt": "Write a function to add two numbers.",
        "metadata": {"entry_point": "add_numbers"},
    }
    raw = "def add_numbers(a, b):\n    return a + b"
    code, ok = compile_preflight(item, raw, _extract_code)
    assert ok
    assert code == raw


def test_compile_preflight_rejects_broken_code() -> None:
    item = {
        "prompt": "Write a function to add two numbers.",
        "metadata": {"entry_point": "add_numbers"},
    }
    _, ok = compile_preflight(
        item, "def add_numbers(a, b)\n    return a + b", _extract_code
    )
    assert not ok


def test_compile_preflight_prefixes_prompt_stub_like_sandbox() -> None:
    item = {
        "prompt": "def add_numbers(a, b):\n",
        "metadata": {"entry_point": "add_numbers"},
    }
    body = "    return a + b"
    code, ok = compile_preflight(item, body, _extract_code)
    assert ok
    assert code.startswith("def add_numbers(a, b):\n")


def test_full_completion_restores_forced_prefill_before_scoring() -> None:
    item = {
        "prompt": "Write a function to add two numbers.",
        "metadata": {"entry_point": "add_numbers"},
    }
    prefill = code_prefill(item)
    generated = "a, b):\n    return a + b\n```"

    def extract_fenced(raw: str, entry_point: str | None) -> str:
        return raw.removeprefix("```python\n").removesuffix("```").strip()

    broken = score_code(item, generated, lambda *_: ("", True), extract_fenced)
    assert broken == (False, False, True)
    restored = score_code(
        item, full_completion(prefill, generated), lambda *_: ("", True), extract_fenced
    )
    assert restored == (True, True, False)


def test_validation_runner_exposes_code_constraint_flag() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_phase1_validation.py"),
            "--help",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--code-constraint" in proc.stdout


def test_score_code_skips_extractor_when_code_cannot_parse() -> None:
    item = {
        "prompt": "Write a function to add two numbers.",
        "metadata": {"entry_point": "add_numbers"},
    }
    calls: list[str] = []

    def extract(item: dict, raw: str) -> tuple[str, bool]:
        calls.append(raw)
        return raw, True

    correct, compile_ok, filtered = score_code(
        item, "def add_numbers(a, b)\n    return a + b", extract, _extract_code
    )
    assert (correct, compile_ok, filtered) == (False, False, True)
    assert calls == []
