"""Offline unit tests for --stop-at-step and scripts/eval_orbit_lm_gpu.py."""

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

from kestrel.knowledge_store import Chunk  # noqa: E402
from kestrel.orbit_lm_gpu import build_preset_config, cosine_lr_schedule  # noqa: E402
from scripts.eval_orbit_lm_gpu import (  # noqa: E402
    _format_inline_rag_prompt,
    _greedy_or_sample_generate,
    eval_domains,
    eval_probes,
    eval_rag_stress,
    eval_reasoning,
    load_orbit_lm_checkpoint,
    run_rag_chat,
)
from scripts.train_orbit_lm_gpu import run_gpu_training  # noqa: E402


def _write_uint16(path: Path, values: np.ndarray) -> None:
    path.write_bytes(np.asarray(values, dtype=np.uint16).tobytes())


def _build_tiny_byte_tokenizer(path: Path, vocab_size: int = 256) -> Path:
    # Assign unique IDs per character first so unk_token (" ") never collides with t{i}.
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
    name: str = "tiny_run",
    loop_count: int = 1,
    max_seq: int = 64,
    steps: int = 4,
    stop_at_step: int | None = None,
    resume_path: Path | None = None,
) -> tuple[Path, dict]:
    data = tmp_path / "data.bin"
    if not data.exists():
        rng = np.random.default_rng(11)
        _write_uint16(data, rng.integers(0, 256, size=1000, dtype=np.uint16))
    out_dir = tmp_path / name
    summary = run_gpu_training(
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
        resume_path=resume_path,
        stop_at_step=stop_at_step,
    )
    return out_dir / "ckpt_final.pt", summary


def test_stop_at_step_preserves_cosine_lr_and_fails_closed(tmp_path: Path) -> None:
    ckpt_half, s1 = _train_tiny_ckpt(tmp_path, name="part1", steps=4, stop_at_step=2)
    assert s1["final_step"] == 2
    assert s1["stop_at_step"] == 2
    assert s1["steps_target"] == 4
    expected_lr_step2 = cosine_lr_schedule(
        1, max_steps=4, peak_lr=1e-3, min_lr_ratio=0.1, warmup_steps=1
    )
    assert abs(s1["history"][-1]["lr"] - round(expected_lr_step2, 8)) < 1e-9

    # Resume seamlessly from step 2 -> step 4.
    _, s2 = _train_tiny_ckpt(
        tmp_path, name="part2", steps=4, stop_at_step=4, resume_path=ckpt_half
    )
    assert s2["start_step"] == 3
    assert s2["final_step"] == 4
    assert s2["tokens_seen"] == 4 * 2 * 64

    # Fail-closed validation on invalid stop_at_step bounds.
    with pytest.raises(ValueError, match="stop_at_step"):
        _train_tiny_ckpt(tmp_path, name="bad_hi", steps=4, stop_at_step=5)
    with pytest.raises(ValueError, match="earlier than resumed"):
        _train_tiny_ckpt(
            tmp_path, name="bad_lo", steps=4, stop_at_step=1, resume_path=ckpt_half
        )


def test_eval_orbit_lm_gpu_all_modes_and_guards(tmp_path: Path) -> None:
    tok_path = _build_tiny_byte_tokenizer(tmp_path / "tok.json", vocab_size=256)
    ckpt_path, _ = _train_tiny_ckpt(
        tmp_path, name="eval_run", loop_count=2, max_seq=128, steps=2
    )

    model, bpe, cfg, step, tok_seen, device, _ = load_orbit_lm_checkpoint(
        ckpt_path=ckpt_path, tokenizer_path=tok_path, cpu=True
    )
    assert step == 2
    assert tok_seen == 2 * 2 * 128
    assert cfg.arm_name == "Orbit_fixed_L2"

    # 1. domains mode
    ho = tmp_path / "heldout_a.bin"
    _write_uint16(ho, np.arange(0, 200, dtype=np.uint16))
    dom = eval_domains(
        model=model,
        cfg=cfg,
        heldout_specs=[("a", ho)],
        seq_len=32,
        max_seqs=4,
        device=device,
    )
    assert dom["a"]["sequences"] == 4
    assert dom["a"]["tokens"] == 128
    assert dom["a"]["loss"] > 0.0 and dom["a"]["perplexity"] > 1.0

    # 2. reasoning mode (smoke n=2 shallow + n=2 deep)
    rs = eval_reasoning(
        model=model,
        bpe=bpe,
        cfg=cfg,
        device=device,
        n_shallow=2,
        n_deep=2,
        reasoning_seed=20260701,
        max_new_tokens=4,
    )
    assert rs["overall"]["items"] == 4
    assert rs["shallow"]["items"] == 2
    assert rs["deep"]["items"] == 2

    # 3. probes mode (validates aggregate_probe_metrics exact key schema!)
    probes_path = tmp_path / "probes.jsonl"
    rows = [
        {
            "id": "p1",
            "depth": 2,
            "probe_type": "modular_chain",
            "prompt": "2 + 3 =",
            "target": "5",
        },
        {
            "id": "p2",
            "depth": 6,
            "probe_type": "variable_binding",
            "prompt": "x = 7. x =",
            "target": "7",
        },
    ]
    probes_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    pr = eval_probes(
        model=model,
        bpe=bpe,
        cfg=cfg,
        probes_path=probes_path,
        device=device,
        max_new_tokens=4,
        max_shallow_depth=4,
        limit=None,
    )
    assert pr["metrics"]["overall"]["items"] == 2
    assert pr["metrics"]["shallow_in_dist"]["items"] == 1
    assert pr["metrics"]["deep_extrapolation"]["items"] == 1
    assert pr["metrics"]["overall"]["mean_target_loss"] is not None

    # 4. ask generation + over-length guard
    out_ids = _greedy_or_sample_generate(
        model=model,
        cfg=cfg,
        prompt_ids=[1, 2, 3],
        device=device,
        max_new_tokens=5,
        temperature=0.0,
    )
    assert len(out_ids) == 5
    with pytest.raises(ValueError, match="must be < max_seq"):
        _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=[1] * cfg.max_seq,
            device=device,
            max_new_tokens=2,
        )

    # 5. Locked path and vocab mismatch must fail closed.
    locked = tmp_path / "locked.jsonl"
    locked.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_probes(
            model=model,
            bpe=bpe,
            cfg=cfg,
            probes_path=locked,
            device=device,
            max_new_tokens=2,
            max_shallow_depth=4,
            limit=None,
        )
    bad_tok = _build_tiny_byte_tokenizer(tmp_path / "tok_bad.json", vocab_size=300)
    with pytest.raises(ValueError, match="Vocab mismatch"):
        load_orbit_lm_checkpoint(ckpt_path=ckpt_path, tokenizer_path=bad_tok, cpu=True)
    # Also confirm preset config hash sanity.
    assert (
        build_preset_config("tiny", loop_count=2, max_seq=128).config_hash
        == cfg.config_hash
    )


def test_eval_orbit_lm_gpu_inline_rag_stress_and_chat(tmp_path: Path) -> None:
    # Exact prompt formatting matches sft_orbit_lm_gpu.py (no double 'Question:').
    hit_chunk = Chunk(chunk_id="f1", text="Alpha-1 code is 42.", source="hard_matched")
    miss_chunk = Chunk(
        chunk_id="no_match", text="No matching memory record found.", source="miss"
    )
    assert (
        _format_inline_rag_prompt(hit_chunk, "Question: What is Alpha-1 code?")
        == "Context: Alpha-1 code is 42.\nQuestion: What is Alpha-1 code?"
    )
    assert (
        _format_inline_rag_prompt(hit_chunk, "What is Alpha-1 code?")
        == "Context: Alpha-1 code is 42.\nQuestion: What is Alpha-1 code?"
    )
    assert (
        _format_inline_rag_prompt(miss_chunk, "Question: What is Beta-2 code?")
        == "Context: (no matching record)\nQuestion: What is Beta-2 code?"
    )

    tok_path = _build_tiny_byte_tokenizer(tmp_path / "tok_rag.json", vocab_size=256)
    ckpt_path, _ = _train_tiny_ckpt(
        tmp_path, name="rag_run", loop_count=1, max_seq=256, steps=2
    )
    model, bpe, cfg, step, _, device, device_name = load_orbit_lm_checkpoint(
        ckpt_path=ckpt_path, tokenizer_path=tok_path, cpu=True
    )

    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        json.dumps({"text": "Background note on solar arrays and voltage curves."})
        + "\n",
        encoding="utf-8",
    )

    # Un-gated Hard-RAG stress test.
    ungated = eval_rag_stress(
        model=model,
        bpe=bpe,
        cfg=cfg,
        device=device,
        corpus_path=corpus_path,
        n_matched=2,
        n_paraphrase=2,
        n_abstention=2,
        rag_seed=20260301,
        abstention_answer="Unknown",
        retrieval_gate=False,
        max_new_tokens=4,
    )
    assert ungated["retrieval_gate"] is False
    assert ungated["bank_facts"] == 4
    assert ungated["corpus_distractor_chunks"] == 1
    assert ungated["items_evaluated"] == 6
    assert ungated["overall"]["items"] == 6
    assert set(ungated["by_slice"].keys()) == {
        "matched_unseen",
        "paraphrase_unseen",
        "missing_abstention",
    }
    assert ungated["by_slice"]["matched_unseen"]["retrieval_hits"] == 2
    assert ungated["by_slice"]["missing_abstention"]["retrieval_misses"] == 0
    assert (
        "distractor_hallucinations" in ungated["by_slice"]["missing_abstention"]
        and "distractor_wilson_ci_95_pct" in ungated["by_slice"]["missing_abstention"]
    )

    # Gated Hard-RAG stress test must mark missing entities as misses.
    gated = eval_rag_stress(
        model=model,
        bpe=bpe,
        cfg=cfg,
        device=device,
        corpus_path=corpus_path,
        n_matched=2,
        n_paraphrase=2,
        n_abstention=2,
        rag_seed=20260301,
        abstention_answer="Unknown",
        retrieval_gate=True,
        max_new_tokens=4,
    )
    assert gated["retrieval_gate"] is True
    assert gated["by_slice"]["missing_abstention"]["retrieval_misses"] == 2
    assert gated["by_slice"]["missing_abstention"]["retrieval_miss_pct"] == 100.0

    # Locked corpus path must fail closed.
    locked = tmp_path / "locked.jsonl"
    locked.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_rag_stress(
            model=model,
            bpe=bpe,
            cfg=cfg,
            device=device,
            corpus_path=locked,
            n_matched=1,
            n_paraphrase=0,
            n_abstention=1,
            rag_seed=20260301,
            abstention_answer="Unknown",
            retrieval_gate=False,
            max_new_tokens=2,
        )

    # Interactive chat REPL smoke test with scripted inputs.
    prompts = iter(["What about solar arrays?", "quit"])
    outputs: list[str] = []
    turns = run_rag_chat(
        model=model,
        bpe=bpe,
        cfg=cfg,
        device=device,
        device_name=device_name,
        ckpt_step=step,
        corpus_path=corpus_path,
        include_synthetic_facts=False,
        fact_seed=1,
        n_seen_facts=0,
        n_unseen_facts=0,
        mem_len=24,
        retrieval_gate=True,
        max_new_tokens=4,
        temperature=0.0,
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
    )
    assert turns == 1
    assert any(line.startswith("Kestrel> ") and "[hit=" in line for line in outputs)
