"""Offline unit tests for scripts/compare_orbit_lm_gpu.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch = pytest.importorskip("torch")
tokenizers = pytest.importorskip("tokenizers")

from scripts.compare_orbit_lm_gpu import (  # noqa: E402
    _score_per_item,
    exact_mcnemar_p,
    paired_bootstrap_stats,
    render_markdown_summary,
)
from scripts.eval_orbit_lm_gpu import load_orbit_lm_checkpoint  # noqa: E402
from scripts.train_orbit_lm_gpu import run_gpu_training  # noqa: E402


def _write_uint16(path: Path, values: np.ndarray) -> None:
    path.write_bytes(np.asarray(values, dtype=np.uint16).tobytes())


def _build_tiny_byte_tokenizer(path: Path, vocab_size: int = 256) -> Path:
    chars = (
        "\n !\"#$%&'()*+,-./0123456789:;<=>?@"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`"
        "abcdefghijklmnopqrstuvwxyz{|}~"
    )
    vocab = {ch: idx for idx, ch in enumerate(chars)}
    for idx in range(len(chars), vocab_size):
        vocab[f"t{idx}"] = idx
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token=" "))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split("", behavior="isolated")
    tok.save(str(path))
    return path


def _train_tiny_ckpt(
    tmp_path: Path,
    *,
    name: str,
    loop_count: int = 1,
    max_seq: int = 256,
    steps: int = 2,
) -> Path:
    data = tmp_path / "data.bin"
    if not data.exists():
        rng = np.random.default_rng(17)
        _write_uint16(data, rng.integers(0, 256, size=1000, dtype=np.uint16))
    out_dir = tmp_path / name
    run_gpu_training(
        preset="tiny",
        loop_count=loop_count,
        max_seq=max_seq,
        rope_theta=10000.0,
        train_bins=[data],
        heldout_specs=[],
        out_dir=out_dir,
        steps=steps,
        batch_size=2,
        grad_accum=1,
        learning_rate=1e-3,
        min_lr_ratio=0.1,
        warmup_steps=1,
        weight_decay=0.1,
        grad_clip=1.0,
        seed=123,
        dtype_name="fp32",
        grad_checkpoint=False,
        adamw8bit=False,
        use_compile=False,
        log_every=1,
        eval_every=0,
        eval_batches=1,
        ckpt_every=0,
        warmup_bench_steps=1,
        peak_tflops=None,
        resume_path=None,
    )
    return out_dir / "ckpt_final.pt"


def test_exact_mcnemar_p_and_validation() -> None:
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(5, 5) == 1.0
    # 10 discordant pairs all one way -> 2 * (0.5^10) = 1/512
    assert abs(exact_mcnemar_p(10, 0) - (1.0 / 512.0)) < 1e-12
    assert abs(exact_mcnemar_p(0, 10) - (1.0 / 512.0)) < 1e-12
    with pytest.raises(ValueError, match="non-negative"):
        exact_mcnemar_p(-1, 2)


def test_paired_bootstrap_stats_and_markdown_render() -> None:
    hits_a = [True, True, False, False, False, True, False, False]
    hits_b = [True, True, True, True, False, True, False, False]
    s1 = paired_bootstrap_stats(
        hits_a,
        hits_b,
        nll_sum_a=16.0,
        tok_a=8,
        nll_sum_b=12.0,
        tok_b=8,
        n_boot=2000,
        seed=20260102,
    )
    s2 = paired_bootstrap_stats(
        hits_a,
        hits_b,
        nll_sum_a=16.0,
        tok_a=8,
        nll_sum_b=12.0,
        tok_b=8,
        n_boot=2000,
        seed=20260102,
    )
    assert s1 == s2  # deterministic
    assert s1["n"] == 8
    assert s1["a_correct"] == 3 and s1["b_correct"] == 5
    assert s1["b_minus_a_hits"] == 2
    assert s1["discordant_b_only"] == 2 and s1["discordant_a_only"] == 0
    assert s1["b_minus_a_loss"] == -0.5

    with pytest.raises(ValueError, match="match in length"):
        paired_bootstrap_stats([True], [True, False])
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap_stats([], [])
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_stats([True], [False], n_boot=0)

    md = render_markdown_summary(
        {
            "label_a": "B1",
            "label_b": "L2",
            "n_boot": 2000,
            "boot_seed": 20260102,
            "git_commit": "abc1234",
            "arm_a": {"ckpt_sha256": "aaa", "tokens_seen": 100},
            "arm_b": {"ckpt_sha256": "bbb", "tokens_seen": 100},
            "domains": {
                "d1": {
                    "tokens": 64,
                    "a_loss": 3.0,
                    "b_loss": 2.9,
                    "b_minus_a_loss": -0.1,
                }
            },
            "paired": {"reasoning": s1},
        }
    )
    assert "## Paired A/B: `L2` minus `B1`" in md
    assert "`d1`" in md and "`-0.1000`" in md
    assert "`reasoning` (`n=8`)" in md


def test_score_per_item_smoke_and_locked_guard(tmp_path: Path) -> None:
    tok_path = _build_tiny_byte_tokenizer(tmp_path / "tok.json", vocab_size=256)
    ckpt_path = _train_tiny_ckpt(
        tmp_path, name="cmp_tiny", loop_count=1, max_seq=256, steps=2
    )
    model, bpe, cfg, _, _, device, _ = load_orbit_lm_checkpoint(
        ckpt_path=ckpt_path, tokenizer_path=tok_path, cpu=True
    )
    probes = tmp_path / "probes.jsonl"
    probes.write_text(
        json.dumps(
            {
                "id": "p1",
                "depth": 2,
                "probe_type": "modular_chain",
                "prompt": "2 + 3 =",
                "target": "5",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps({"text": "Background note on voltage curves."}) + "\n",
        encoding="utf-8",
    )
    ho = tmp_path / "ho.bin"
    _write_uint16(ho, np.arange(0, 200, dtype=np.uint16))

    res = _score_per_item(
        model=model,
        bpe=bpe,
        cfg=cfg,
        device=device,
        n_shallow=1,
        n_deep=1,
        reasoning_seed=20260701,
        max_new_tokens_reasoning=4,
        probes_path=probes,
        max_new_tokens_probes=4,
        corpus_path=corpus,
        rag_seed=20260301,
        n_matched=1,
        n_paraphrase=1,
        n_abstention=1,
        abstention_answer="Unknown",
        max_new_tokens_rag=4,
        heldout_specs=[("d1", ho)],
        seq_len=32,
        max_seqs=2,
    )
    assert len(res["suites"]["reasoning"]["hits"]) == 2
    assert len(res["suites"]["probes"]["hits"]) == 1
    assert len(res["suites"]["rag_ungated_overall"]["hits"]) == 3
    assert len(res["suites"]["rag_ungated_abstention"]["hits"]) == 1
    assert len(res["suites"]["rag_gated_overall"]["hits"]) == 3
    assert res["domains"]["d1"]["sequences"] == 2

    locked = tmp_path / "locked.jsonl"
    locked.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _score_per_item(
            model=model,
            bpe=bpe,
            cfg=cfg,
            device=device,
            n_shallow=1,
            n_deep=0,
            reasoning_seed=1,
            max_new_tokens_reasoning=2,
            probes_path=locked,
            max_new_tokens_probes=2,
            corpus_path=None,
            rag_seed=1,
            n_matched=0,
            n_paraphrase=0,
            n_abstention=0,
            abstention_answer="Unknown",
            max_new_tokens_rag=2,
            heldout_specs=[],
            seq_len=32,
            max_seqs=1,
        )
