"""Hardware-free tests for the V2 base-model screen."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_v2_base_screen import (
    build_report,
    resolve_sources,
    slug,
    stop_tokens,
)


def _args(**overrides: object) -> SimpleNamespace:
    base: dict[str, object] = {
        "model_id": "Qwen/Qwen3.5-2B",
        "tokenizer_id": None,
        "gguf_path": None,
        "seed": 20260102,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_resolve_sources_defaults_to_nf4() -> None:
    assert resolve_sources(_args()) == (
        "Qwen/Qwen3.5-2B",
        "nf4",
        "Qwen/Qwen3.5-2B",
    )


def test_resolve_sources_gguf_requires_tokenizer(tmp_path: object) -> None:
    gguf = tmp_path / "qwen3.5-2b-q4_k_m.gguf"  # type: ignore[operator]
    gguf.write_bytes(b"not a real model")  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="tokenizer"):
        resolve_sources(_args(gguf_path=gguf))
    assert resolve_sources(_args(gguf_path=gguf, tokenizer_id="Qwen/Qwen3.5-2B")) == (
        "Qwen/Qwen3.5-2B",
        "gguf",
        "qwen3.5-2b-q4_k_m.gguf",
    )


def test_resolve_sources_rejects_missing_gguf(tmp_path: object) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_sources(
            _args(gguf_path=tmp_path / "missing.gguf", tokenizer_id="Qwen/Qwen3.5-2B")  # type: ignore[operator]
        )


def test_stop_tokens_only_for_mcq() -> None:
    assert stop_tokens("math", "nf4") is None
    assert stop_tokens("code", "gguf") is None
    assert stop_tokens("science_mcq", "nf4") == [198, 271]
    assert stop_tokens("knowledge_mcq", "gguf") == ["\n"]


def test_slug_is_safe_and_bounded() -> None:
    assert slug("Qwen/Qwen3.5-2B") == "Qwen_Qwen3.5-2B"
    assert slug("/tmp/../x y.gguf") == "tmp_.._x_y.gguf"
    assert len(slug("a" * 200)) == 80


def test_script_imports_with_competing_scripts_package(tmp_path: Path) -> None:
    foreign_scripts = tmp_path / "scripts"
    foreign_scripts.mkdir()
    (foreign_scripts / "__init__.py").write_text("", encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_v2_base_screen.py"),
            "--help",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--gguf-path" in proc.stdout


def test_build_report_is_aggregate_only_and_marks_vram_cap() -> None:
    records = [
        {
            "item_id": "secret-item",
            "group": "math",
            "correct": True,
            "tokens_generated": 12,
            "truncated": False,
            "wall_time_ms": 100.0,
            "net_energy_joules": 10.0,
            "gross_energy_joules": 11.0,
            "nvml_process_vram_mb": 1400.0,
        }
    ]
    report = build_report(
        records=records,
        tokenizer_id="Qwen/Qwen3.5-2B",
        quantisation="nf4",
        model_label="Qwen/Qwen3.5-2B",
        args=_args(),
        vram_mb=1400.0,
    )
    assert report["step"] == "v2_base_screen"
    assert report["config"]["adapter"] is None
    assert report["config"]["code_constraint"] is False
    assert report["config"]["context_length"] == 2048
    assert report["systems"]["candidate"]["accuracy_pct"] == 100.0
    assert report["vram"]["within_cap"] is True
    assert "secret-item" not in str(report)
    assert (
        build_report(
            records=records,
            tokenizer_id="x",
            quantisation="nf4",
            model_label="x",
            args=_args(),
            vram_mb=1600.0,
        )["vram"]["within_cap"]
        is False
    )


def test_build_report_can_label_reserve_split() -> None:
    records = [
        {
            "item_id": "x",
            "group": "math",
            "correct": True,
            "tokens_generated": 1,
            "truncated": False,
            "wall_time_ms": 1.0,
            "net_energy_joules": 1.0,
            "gross_energy_joules": 1.0,
            "nvml_process_vram_mb": 1000.0,
        }
    ]
    report = build_report(
        records=records,
        tokenizer_id="x",
        quantisation="nf4",
        model_label="x",
        args=_args(split_label="reserve_checkable"),
        vram_mb=1000.0,
    )
    assert report["split"] == "reserve_checkable"
