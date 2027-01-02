#!/usr/bin/env python3
"""Paired A/B evaluation & report generator for two orbit_lm_gpu checkpoints.

Scores two checkpoints (e.g., ``B1_modern`` vs ``Orbit_fixed_L2``, or ``0.30B`` vs
``1.30B``) on identical items and computes:
  - exact non-wrapping held-out domain cross-entropy & perplexity (when ``--heldout`` given)
  - paired bootstrap 95% CIs (``10,000`` resamples, ``seed=20260102``) + exact
    two-sided McNemar ``p`` for:
      * disjoint reasoning suite (``n=200`` default, PR #151 strict extractor)
      * eval-only Suite v3 depth probes (when ``--probes`` given; locked splits rejected)
      * 3-slice inline-RAG stress suite (un-gated & gated, when ``--corpus`` given)
  - optional Markdown summary rendered directly from the JSON payload (no retyping).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.orbit_lm_gpu import sha256_file  # noqa: E402
from kestrel.orbit_memory import (  # noqa: E402
    build_hard_rag_suite,
    build_reasoning_eval_suite,
    fact_answer_match,
)
from kestrel.orbit_probes import (  # noqa: E402
    assert_not_locked_path,
    encode_probe_pair,
    extract_probe_answer,
    load_probe_items,
)
from scripts.eval_orbit_lm_gpu import (  # noqa: E402
    _format_inline_rag_prompt,
    _greedy_or_sample_generate,
    _parse_heldout_spec,
    _score_target_loss,
    eval_domains,
    load_orbit_lm_checkpoint,
)
from scripts.run_phase1_validation import wilson_ci  # noqa: E402
from scripts.train_orbit_memory import (  # noqa: E402
    _build_memory_bank,
    _load_corpus_tokens_and_snippets,
)

LOGGER = logging.getLogger("compare_orbit_lm_gpu")


def _git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def exact_mcnemar_p(discordant_b: int, discordant_a: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pair counts."""
    if discordant_b < 0 or discordant_a < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = discordant_b + discordant_a
    if n == 0:
        return 1.0
    k = min(discordant_b, discordant_a)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_stats(
    hits_a: list[bool],
    hits_b: list[bool],
    *,
    nll_sum_a: float = 0.0,
    tok_a: int = 0,
    nll_sum_b: float = 0.0,
    tok_b: int = 0,
    n_boot: int = 10_000,
    seed: int = 20260102,
) -> dict[str, Any]:
    """Compute Wilson CIs, paired bootstrap CI (B - A), and exact McNemar p."""
    if len(hits_a) != len(hits_b):
        raise ValueError(
            f"Paired hit vectors must match in length: {len(hits_a)} vs {len(hits_b)}"
        )
    n = len(hits_a)
    if n == 0:
        raise ValueError("Paired hit vectors cannot be empty")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    a_sum = sum(1 for h in hits_a if h)
    b_sum = sum(1 for h in hits_b if h)
    b_only = sum(1 for a, b in zip(hits_a, hits_b) if (not a and b))
    a_only = sum(1 for a, b in zip(hits_a, hits_b) if (a and not b))

    lo_a, hi_a = wilson_ci(a_sum, n)
    lo_b, hi_b = wilson_ci(b_sum, n)

    diffs = [int(b) - int(a) for a, b in zip(hits_a, hits_b)]
    rng = random.Random(seed)
    boot = [
        100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    ]
    boot.sort()
    ci_lo = boot[int(0.025 * n_boot)]
    ci_hi = boot[min(n_boot - 1, int(0.975 * n_boot))]

    out: dict[str, Any] = {
        "n": n,
        "a_correct": a_sum,
        "a_pct": round(100.0 * a_sum / n, 2),
        "a_wilson_ci_95_pct": [round(lo_a, 2), round(hi_a, 2)],
        "b_correct": b_sum,
        "b_pct": round(100.0 * b_sum / n, 2),
        "b_wilson_ci_95_pct": [round(lo_b, 2), round(hi_b, 2)],
        "b_minus_a_hits": b_sum - a_sum,
        "b_minus_a_pp": round(100.0 * (b_sum - a_sum) / n, 2),
        "boot_ci_95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "discordant_b_only": b_only,
        "discordant_a_only": a_only,
        "mcnemar_exact_p": round(exact_mcnemar_p(b_only, a_only), 6),
    }
    if tok_a > 0 and tok_b > 0:
        loss_a = nll_sum_a / tok_a
        loss_b = nll_sum_b / tok_b
        out["a_mean_target_loss"] = round(loss_a, 4)
        out["b_mean_target_loss"] = round(loss_b, 4)
        out["b_minus_a_loss"] = round(loss_b - loss_a, 4)
    return out


def _score_per_item(
    *,
    model: Any,
    bpe: Any,
    cfg: Any,
    device: Any,
    n_shallow: int,
    n_deep: int,
    reasoning_seed: int,
    max_new_tokens_reasoning: int,
    probes_path: Path | None,
    max_new_tokens_probes: int,
    corpus_path: Path | None,
    rag_seed: int,
    n_matched: int,
    n_paraphrase: int,
    n_abstention: int,
    abstention_answer: str,
    max_new_tokens_rag: int,
    heldout_specs: list[tuple[str, Path]],
    seq_len: int,
    max_seqs: int,
) -> dict[str, Any]:
    encode_fn = lambda s: list(bpe.encode(s).ids)  # noqa: E731
    decode_fn = lambda ids: bpe.decode(ids)  # noqa: E731

    out: dict[str, Any] = {"suites": {}, "domains": {}}
    if heldout_specs:
        out["domains"] = eval_domains(
            model=model,
            cfg=cfg,
            heldout_specs=heldout_specs,
            seq_len=seq_len,
            max_seqs=max_seqs,
            device=device,
        )

    # 1. Disjoint reasoning suite
    rs_items = build_reasoning_eval_suite(
        seed=reasoning_seed, n_shallow=n_shallow, n_deep=n_deep
    )
    rs_hits: list[bool] = []
    rs_nll = 0.0
    rs_tok = 0
    rs_non_bare = 0
    for it in rs_items:
        p_ids, t_ids = encode_probe_pair(
            it.question, it.expected_answer, encode_fn, max_seq=cfg.max_seq
        )
        nll, n_tok = _score_target_loss(
            model=model, cfg=cfg, prompt_ids=p_ids, target_ids=t_ids, device=device
        )
        g_ids = _greedy_or_sample_generate(
            model=model,
            cfg=cfg,
            prompt_ids=p_ids,
            device=device,
            max_new_tokens=max_new_tokens_reasoning,
            stop_on_probe_int=True,
            decode_fn=decode_fn,
        )
        decoded = decode_fn(g_ids)
        pred = extract_probe_answer(decoded)
        hit = pred == it.expected_answer
        if hit and decoded.strip() != pred:
            rs_non_bare += 1
        rs_hits.append(hit)
        rs_nll += nll
        rs_tok += n_tok
    out["suites"]["reasoning"] = {
        "hits": rs_hits,
        "nll_sum": rs_nll,
        "tokens": rs_tok,
        "non_bare_hits": rs_non_bare,
    }

    # 2. Eval-only Suite v3 depth probes (optional)
    if probes_path is not None:
        assert_not_locked_path(probes_path)
        pr_items = load_probe_items(probes_path)
        pr_hits: list[bool] = []
        pr_nll = 0.0
        pr_tok = 0
        pr_non_bare = 0
        for pr in pr_items:
            target = str(pr["target"]).strip()
            p_ids, t_ids = encode_probe_pair(
                pr["prompt"], target, encode_fn, max_seq=cfg.max_seq
            )
            nll, n_tok = _score_target_loss(
                model=model, cfg=cfg, prompt_ids=p_ids, target_ids=t_ids, device=device
            )
            g_ids = _greedy_or_sample_generate(
                model=model,
                cfg=cfg,
                prompt_ids=p_ids,
                device=device,
                max_new_tokens=max_new_tokens_probes,
                stop_on_probe_int=True,
                decode_fn=decode_fn,
            )
            decoded = decode_fn(g_ids)
            pred = extract_probe_answer(decoded)
            hit = pred == target
            if hit and decoded.strip() != pred:
                pr_non_bare += 1
            pr_hits.append(hit)
            pr_nll += nll
            pr_tok += n_tok
        out["suites"]["probes"] = {
            "hits": pr_hits,
            "nll_sum": pr_nll,
            "tokens": pr_tok,
            "non_bare_hits": pr_non_bare,
        }

    # 3. Inline-RAG Hard-RAG stress suite (un-gated & gated, optional)
    if corpus_path is not None:
        assert_not_locked_path(corpus_path)
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Missing corpus file: {corpus_path}")
        bank_facts, rag_items = build_hard_rag_suite(
            seed=rag_seed,
            n_matched=n_matched,
            n_paraphrase=n_paraphrase,
            n_abstention=n_abstention,
            abstention_answer=abstention_answer,
        )
        _, snippets = _load_corpus_tokens_and_snippets(
            corpus_path, bpe, max_corpus_chunks=1500
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem_index = _build_memory_bank(
                store_dir=Path(tmp_dir) / "store",
                corpus_snippets=snippets,
                facts=bank_facts,
                tokenizer=bpe,
                mem_len=24,
                build_store=False,
            )
        for gate_name, use_gate in (("rag_ungated", False), ("rag_gated", True)):
            ov_hits: list[bool] = []
            abs_hits: list[bool] = []
            ov_nll = 0.0
            ov_tok = 0
            abs_nll = 0.0
            abs_tok = 0
            for it in rag_items:
                chunk, _ = mem_index.lookup([it.question], confidence_gate=use_gate)[0]
                rag_p = _format_inline_rag_prompt(chunk, it.question)
                p_ids, t_ids = encode_probe_pair(
                    rag_p, it.expected_answer, encode_fn, max_seq=cfg.max_seq
                )
                nll, n_tok = _score_target_loss(
                    model=model,
                    cfg=cfg,
                    prompt_ids=p_ids,
                    target_ids=t_ids,
                    device=device,
                )
                g_ids = _greedy_or_sample_generate(
                    model=model,
                    cfg=cfg,
                    prompt_ids=p_ids,
                    device=device,
                    max_new_tokens=max_new_tokens_rag,
                    stop_on_probe_int=True,
                    decode_fn=decode_fn,
                )
                hit = fact_answer_match(decode_fn(g_ids), it.expected_answer)
                ov_hits.append(hit)
                ov_nll += nll
                ov_tok += n_tok
                if it.slice_name == "missing_abstention":
                    abs_hits.append(hit)
                    abs_nll += nll
                    abs_tok += n_tok
            out["suites"][f"{gate_name}_overall"] = {
                "hits": ov_hits,
                "nll_sum": ov_nll,
                "tokens": ov_tok,
                "non_bare_hits": 0,
            }
            if abs_hits:
                out["suites"][f"{gate_name}_abstention"] = {
                    "hits": abs_hits,
                    "nll_sum": abs_nll,
                    "tokens": abs_tok,
                    "non_bare_hits": 0,
                }
    return out


def render_markdown_summary(payload: dict[str, Any]) -> str:
    """Render a compact Markdown A/B report strictly from the JSON payload."""
    la = payload["label_a"]
    lb = payload["label_b"]
    lines = [
        f"## Paired A/B: `{lb}` minus `{la}`",
        "",
        f"- Bootstrap: `{payload['n_boot']}` resamples, `seed={payload['boot_seed']}`",
        f"- Git commit: `{payload['git_commit']}`",
        f"- `{la}` ckpt SHA-256: `{payload['arm_a']['ckpt_sha256']}` (`tokens_seen={payload['arm_a']['tokens_seen']}`)",
        f"- `{lb}` ckpt SHA-256: `{payload['arm_b']['ckpt_sha256']}` (`tokens_seen={payload['arm_b']['tokens_seen']}`)",
        "",
    ]
    if payload.get("domains"):
        lines.extend(
            [
                "### Held-Out Domains (Non-Wrapping)",
                "",
                f"| Domain | Tokens | `{la}` loss | `{lb}` loss | `Δ ({lb} − {la})` |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, row in payload["domains"].items():
            lines.append(
                f"| `{name}` | `{row['tokens']}` | `{row['a_loss']}` | `{row['b_loss']}` | `{row['b_minus_a_loss']:+.4f}` |"
            )
        lines.append("")

    lines.extend(
        [
            "### Paired Suite Comparison",
            "",
            f"| Suite | `{la}` | `{lb}` | `Δ ({lb} − {la})` [95% CI] | Disc. (`{lb}/{la}`) | Exact `p` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, s in payload["paired"].items():
        lines.append(
            f"| `{name}` (`n={s['n']}`) | "
            f"`{s['a_correct']}/{s['n']}` (`{s['a_pct']}%`) | "
            f"`{s['b_correct']}/{s['n']}` (`{s['b_pct']}%`) | "
            f"`{s['b_minus_a_pp']:+.2f} pp [{s['boot_ci_95_pp'][0]:+.2f}, {s['boot_ci_95_pp'][1]:+.2f}]` | "
            f"`{s['discordant_b_only']}/{s['discordant_a_only']}` | "
            f"`{s['mcnemar_exact_p']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-a", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path, required=True)
    parser.add_argument("--label-a", type=str, default="A")
    parser.add_argument("--label-b", type=str, default="B")
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--probes", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument(
        "--heldout", action="append", default=[], help="NAME=PATH (repeatable)"
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-seqs", type=int, default=160)
    parser.add_argument("--n-shallow", type=int, default=100)
    parser.add_argument("--n-deep", type=int, default=100)
    parser.add_argument("--reasoning-seed", type=int, default=20260701)
    parser.add_argument("--rag-seed", type=int, default=20260301)
    parser.add_argument("--n-matched", type=int, default=100)
    parser.add_argument("--n-paraphrase", type=int, default=100)
    parser.add_argument("--n-abstention", type=int, default=100)
    parser.add_argument("--abstention-answer", type=str, default="Unknown")
    parser.add_argument("--max-new-tokens-reasoning", type=int, default=32)
    parser.add_argument("--max-new-tokens-probes", type=int, default=32)
    parser.add_argument("--max-new-tokens-rag", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--boot-seed", type=int, default=20260102)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert_not_locked_path(args.out_json)
    if args.out_md is not None:
        assert_not_locked_path(args.out_md)
    heldout_specs = [_parse_heldout_spec(raw) for raw in args.heldout]

    results_by_arm: dict[str, dict[str, Any]] = {}
    meta_by_arm: dict[str, dict[str, Any]] = {}
    for key, ckpt_path in (("a", args.ckpt_a), ("b", args.ckpt_b)):
        model, bpe, cfg, step, tok_seen, device, dev_name = load_orbit_lm_checkpoint(
            ckpt_path=ckpt_path,
            tokenizer_path=args.bpe_tokenizer,
            fp16=args.fp16,
            bf16=args.bf16,
            cpu=args.cpu,
        )
        results_by_arm[key] = _score_per_item(
            model=model,
            bpe=bpe,
            cfg=cfg,
            device=device,
            n_shallow=args.n_shallow,
            n_deep=args.n_deep,
            reasoning_seed=args.reasoning_seed,
            max_new_tokens_reasoning=args.max_new_tokens_reasoning,
            probes_path=args.probes,
            max_new_tokens_probes=args.max_new_tokens_probes,
            corpus_path=args.corpus,
            rag_seed=args.rag_seed,
            n_matched=args.n_matched,
            n_paraphrase=args.n_paraphrase,
            n_abstention=args.n_abstention,
            abstention_answer=args.abstention_answer,
            max_new_tokens_rag=args.max_new_tokens_rag,
            heldout_specs=heldout_specs,
            seq_len=args.seq_len,
            max_seqs=args.max_seqs,
        )
        meta_by_arm[key] = {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": sha256_file(ckpt_path),
            "arm": cfg.arm_name,
            "config_hash": cfg.config_hash,
            "ckpt_step": step,
            "tokens_seen": tok_seen,
            "device_name": dev_name,
        }
        del model

    paired: dict[str, Any] = {}
    for suite_name in results_by_arm["a"]["suites"]:
        sa = results_by_arm["a"]["suites"][suite_name]
        sb = results_by_arm["b"]["suites"][suite_name]
        row = paired_bootstrap_stats(
            sa["hits"],
            sb["hits"],
            nll_sum_a=sa["nll_sum"],
            tok_a=sa["tokens"],
            nll_sum_b=sb["nll_sum"],
            tok_b=sb["tokens"],
            n_boot=args.n_boot,
            seed=args.boot_seed,
        )
        row["a_non_bare_hits"] = sa["non_bare_hits"]
        row["b_non_bare_hits"] = sb["non_bare_hits"]
        paired[suite_name] = row

    domains: dict[str, Any] = {}
    for dom_name in results_by_arm["a"]["domains"]:
        da = results_by_arm["a"]["domains"][dom_name]
        db = results_by_arm["b"]["domains"][dom_name]
        domains[dom_name] = {
            "tokens": da["tokens"],
            "a_loss": da["loss"],
            "a_ppl": da["perplexity"],
            "b_loss": db["loss"],
            "b_ppl": db["perplexity"],
            "b_minus_a_loss": round(db["loss"] - da["loss"], 4),
        }

    payload: dict[str, Any] = {
        "step": "compare_orbit_lm_gpu",
        "eval_only": True,
        "git_commit": _git_rev(),
        "label_a": args.label_a,
        "label_b": args.label_b,
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "tokenizer": str(args.bpe_tokenizer),
        "tokenizer_sha256": sha256_file(args.bpe_tokenizer),
        "probes_sha256": sha256_file(args.probes) if args.probes else None,
        "corpus_sha256": sha256_file(args.corpus) if args.corpus else None,
        "arm_a": meta_by_arm["a"],
        "arm_b": meta_by_arm["b"],
        "domains": domains,
        "paired": paired,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s (%.2fs)", args.out_json, payload["wall_time_sec"])
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_summary(payload), encoding="utf-8")
        LOGGER.info("Wrote %s", args.out_md)


if __name__ == "__main__":
    main()
