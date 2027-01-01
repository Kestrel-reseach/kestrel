#!/usr/bin/env python3
"""Build a mixed uint16 token corpus (prose + math CoT + code + textbooks).

Uses the existing private BPE tokenizer (never retrains it, never touches
locked splits, and enforces split="train" on every Hugging Face source).
Writes:
  - train.bin            (block-shuffled uint16 mix across all sources)
  - heldout_<source>.bin (disjoint per-source held-out uint16 slices)
  - manifest.json        (URLs, licences, dates, SHA-256s, token counts, overlap)

All outputs must live in a private directory outside git.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import random
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
for path in (WORKSPACE_ROOT / "kestrel-eval", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kestrel.orbit_probes import assert_not_locked_path  # noqa: E402

DATE_VERIFIED = "2026-12-24"
UINT16_MAX = 65535


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str
    config: str | None
    split: str
    license: str
    url: str
    date_verified: str
    formatter: str
    require_full_pass: bool = False


VERIFIED_SOURCES: dict[str, SourceSpec] = {
    "fineweb_edu": SourceSpec(
        name="fineweb_edu",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        split="train",
        license="odc-by",
        url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        date_verified=DATE_VERIFIED,
        formatter="text",
    ),
    "finemath_4plus": SourceSpec(
        name="finemath_4plus",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        license="odc-by",
        url="https://huggingface.co/datasets/HuggingFaceTB/finemath",
        date_verified=DATE_VERIFIED,
        formatter="text",
    ),
    "gsm8k_train": SourceSpec(
        name="gsm8k_train",
        repo="openai/gsm8k",
        config="main",
        split="train",
        license="MIT",
        url="https://huggingface.co/datasets/openai/gsm8k",
        date_verified=DATE_VERIFIED,
        formatter="qa_gsm8k",
    ),
    "opencode_instruct": SourceSpec(
        name="opencode_instruct",
        repo="nvidia/OpenCodeInstruct",
        config=None,
        split="train",
        license="CC-BY-4.0",
        url="https://huggingface.co/datasets/nvidia/OpenCodeInstruct",
        date_verified=DATE_VERIFIED,
        formatter="code_io",
        require_full_pass=True,
    ),
    "sc2_exec_code": SourceSpec(
        name="sc2_exec_code",
        repo="bigcode/self-oss-instruct-sc2-exec-filter-50k",
        config=None,
        split="train",
        license="odc-by",
        url="https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k",
        date_verified=DATE_VERIFIED,
        formatter="code_inst",
    ),
    "cosmopedia_v2": SourceSpec(
        name="cosmopedia_v2",
        repo="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        split="train",
        license="odc-by",
        url="https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus",
        date_verified=DATE_VERIFIED,
        formatter="text",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def validate_source_split(spec: SourceSpec) -> None:
    if spec.split != "train":
        raise ValueError(
            f"Refusing non-train split {spec.split!r} for source {spec.name!r}"
        )


def _passes_full_test_score(raw_score: Any) -> bool:
    if raw_score is None:
        return False
    try:
        return float(raw_score) >= 1.0
    except (TypeError, ValueError):
        return False


def format_source_record(spec: SourceSpec, row: dict[str, Any]) -> str | None:
    """Format one verified dataset row into clean causal-LM text, or None to skip."""
    if spec.formatter == "text":
        text = str(row.get("text") or "").strip()
        return f"{text}\n\n" if text else None
    if spec.formatter == "qa_gsm8k":
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            return None
        return f"Question: {q}\nSolution:\n{a}\n\n"
    if spec.formatter == "code_io":
        if spec.require_full_pass and not _passes_full_test_score(
            row.get("average_test_score")
        ):
            return None
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inp or not out:
            return None
        return f"Task: {inp}\nSolution:\n{out}\n\n"
    if spec.formatter == "code_inst":
        inst = str(row.get("instruction") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not inst or not resp:
            return None
        return f"Task: {inst}\nSolution:\n{resp}\n\n"
    raise ValueError(f"Unknown formatter {spec.formatter!r} for {spec.name!r}")


def is_heldout_doc(text: str, heldout_pct: float) -> bool:
    """Deterministic document-level holdout routing via SHA-256."""
    if not (0.0 <= heldout_pct < 100.0):
        raise ValueError(f"heldout_pct must be in [0, 100), got {heldout_pct}")
    if heldout_pct == 0.0:
        return False
    digest = hashlib.sha256(normalize_text(text).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return bucket < int(round(heldout_pct * 100.0))


def load_excluded_prompts(path: Path) -> set[str]:
    """Load normalized prompt strings from an eval-only JSONL file (never locked)."""
    assert_not_locked_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing exclude JSONL file: {path}")
    prompts: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            for key in ("prompt", "question", "input"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    norm = normalize_text(val)
                    if len(norm) >= 12:
                        prompts.add(norm)
    return prompts


def contains_excluded_prompt(text: str, excluded: set[str]) -> bool:
    if not excluded:
        return False
    norm = normalize_text(text)
    return any(p in norm for p in excluded)


def parse_source_budget(raw: str) -> tuple[str, int]:
    if "=" not in raw:
        raise ValueError(f"Expected SOURCE=TOKENS, got {raw!r}")
    name, count_str = raw.split("=", 1)
    name = name.strip()
    if name not in VERIFIED_SOURCES:
        raise ValueError(
            f"Unknown source {name!r}; allowed: {sorted(VERIFIED_SOURCES)}"
        )
    budget = int(count_str.replace("_", "").strip())
    if budget < 0:
        raise ValueError(f"Token budget must be >= 0 for {name!r}, got {budget}")
    return name, budget


def parse_skip_docs(entries: list[str] | None) -> dict[str, int]:
    """Parse repeatable SOURCE=N --skip-docs arguments with strict validation."""
    skip_map: dict[str, int] = {}
    for raw in entries or []:
        if "=" not in raw:
            raise ValueError(f"Expected SOURCE=N for --skip-docs, got {raw!r}")
        name, count_str = raw.split("=", 1)
        name = name.strip()
        if name not in VERIFIED_SOURCES:
            raise ValueError(
                f"Unknown source {name!r} in --skip-docs; allowed: {sorted(VERIFIED_SOURCES)}"
            )
        if name in skip_map:
            raise ValueError(f"Duplicate --skip-docs entry for source {name!r}")
        count = int(count_str.replace("_", "").strip())
        if count < 0:
            raise ValueError(f"Skip count must be >= 0 for {name!r}, got {count}")
        skip_map[name] = count
    return skip_map


def iter_after_skip(dataset: Iterable[Any], skip_docs: int) -> Iterable[Any]:
    """Yield raw dataset rows after skipping the first ``skip_docs`` documents."""
    if skip_docs < 0:
        raise ValueError(f"skip_docs must be >= 0, got {skip_docs}")
    if skip_docs == 0:
        return dataset
    skip_fn = getattr(dataset, "skip", None)
    if callable(skip_fn):
        return skip_fn(skip_docs)
    return itertools.islice(iter(dataset), skip_docs, None)


def mix_token_arrays_shuffled(
    source_bins: dict[str, Path],
    out_path: Path,
    *,
    block_size: int = 2048,
    seed: int = 20260402,
    max_tokens_per_shard: int | None = None,
) -> dict[str, Any]:
    """Shuffle fixed-size blocks from per-source uint16 .bin files into train.bin or shards."""
    if block_size < 64:
        raise ValueError(f"block_size must be >= 64, got {block_size}")
    if max_tokens_per_shard is not None and max_tokens_per_shard <= 0:
        raise ValueError(
            f"max_tokens_per_shard must be > 0, got {max_tokens_per_shard}"
        )
    mmaps: dict[str, np.memmap] = {}
    blocks: list[tuple[str, int]] = []
    source_counts: dict[str, int] = {}

    for name, path in sorted(source_bins.items()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing source bin: {path}")
        size_bytes = path.stat().st_size
        if size_bytes % 2 != 0:
            raise ValueError(f"Odd byte size in uint16 file: {path}")
        n_toks = size_bytes // 2
        n_blocks = n_toks // block_size
        if n_blocks == 0:
            source_counts[name] = 0
            continue
        mmaps[name] = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_toks,))
        blocks.extend((name, bi) for bi in range(n_blocks))
        source_counts[name] = n_blocks * block_size

    if not blocks:
        raise ValueError("No complete blocks available to mix")

    rng = random.Random(seed)
    rng.shuffle(blocks)

    if max_tokens_per_shard is None:
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        total_tokens = 0
        with tmp_path.open("wb") as handle:
            for name, bi in blocks:
                start = bi * block_size
                chunk = np.asarray(
                    mmaps[name][start : start + block_size], dtype=np.uint16
                )
                handle.write(chunk.tobytes())
                total_tokens += block_size
        tmp_path.replace(out_path)
        return {
            "total_tokens": total_tokens,
            "block_size": block_size,
            "total_blocks": len(blocks),
            "tokens_by_source": source_counts,
            "seed": seed,
        }

    out_path.mkdir(parents=True, exist_ok=True)
    shards_meta: list[dict[str, Any]] = []
    total_tokens = 0
    shard_idx = 0
    shard_tokens = 0
    shard_digest = hashlib.sha256()
    shard_tmp: Path | None = None
    shard_final: Path | None = None
    shard_handle: Any = None

    def _open_shard(idx: int) -> None:
        nonlocal shard_tokens, shard_digest, shard_tmp, shard_final, shard_handle
        shard_name = f"shard_{idx:04d}.bin"
        shard_final = out_path / shard_name
        shard_tmp = out_path / f"{shard_name}.tmp"
        shard_handle = shard_tmp.open("wb")
        shard_tokens = 0
        shard_digest = hashlib.sha256()

    def _close_shard() -> None:
        nonlocal shard_handle, shard_tmp, shard_final, shard_idx
        if shard_handle is None:
            return
        shard_handle.close()
        shard_handle = None
        assert shard_tmp is not None and shard_final is not None
        shard_tmp.replace(shard_final)
        shards_meta.append(
            {
                "path": f"{out_path.name}/{shard_final.name}",
                "tokens": shard_tokens,
                "bytes": shard_tokens * 2,
                "sha256": shard_digest.hexdigest(),
            }
        )
        shard_idx += 1

    try:
        for name, bi in blocks:
            start = bi * block_size
            chunk = np.asarray(mmaps[name][start : start + block_size], dtype=np.uint16)
            offset = 0
            while offset < len(chunk):
                if shard_handle is None:
                    _open_shard(shard_idx)
                room = max_tokens_per_shard - shard_tokens
                take = min(room, len(chunk) - offset)
                raw_bytes = chunk[offset : offset + take].tobytes()
                shard_handle.write(raw_bytes)
                shard_digest.update(raw_bytes)
                shard_tokens += take
                total_tokens += take
                offset += take
                if shard_tokens >= max_tokens_per_shard:
                    _close_shard()
        _close_shard()
    except BaseException:
        if shard_handle is not None:
            shard_handle.close()
        raise

    return {
        "total_tokens": total_tokens,
        "block_size": block_size,
        "total_blocks": len(blocks),
        "tokens_by_source": source_counts,
        "seed": seed,
        "max_tokens_per_shard": max_tokens_per_shard,
        "shards": shards_meta,
    }


def _stream_source_to_bins(
    spec: SourceSpec,
    *,
    tokenizer: Any,
    target_train_tokens: int,
    train_bin_out: Path,
    heldout_bin_out: Path,
    heldout_pct: float,
    excluded_prompts: set[str],
    max_heldout_tokens: int,
    skip_docs: int = 0,
    log_every_docs: int = 5000,
) -> dict[str, Any]:
    from datasets import load_dataset

    validate_source_split(spec)
    ds = (
        load_dataset(spec.repo, spec.config, split=spec.split, streaming=True)
        if spec.config
        else load_dataset(spec.repo, split=spec.split, streaming=True)
    )
    ds = iter_after_skip(ds, skip_docs)

    train_tokens = 0
    heldout_tokens = 0
    docs_seen = 0
    docs_skipped_filter = 0
    docs_dropped_overlap = 0
    train_docs = 0
    heldout_docs = 0
    train_buf: list[int] = []
    heldout_buf: list[int] = []
    flush_threshold = 200_000
    target_heldout_tokens = (
        min(
            max_heldout_tokens,
            max(1, int(round(target_train_tokens * heldout_pct / 100.0))),
        )
        if heldout_pct > 0.0 and max_heldout_tokens > 0
        else 0
    )

    row_iter = iter(ds)
    try:
        with (
            train_bin_out.open("wb") as f_train,
            heldout_bin_out.open("wb") as f_held,
        ):

            def _flush(buf: list[int], handle: Any) -> None:
                if buf:
                    arr = np.asarray(buf, dtype=np.uint16)
                    handle.write(arr.tobytes())
                    buf.clear()

            for row in row_iter:
                docs_seen += 1
                text = format_source_record(spec, row)
                if text is None:
                    docs_skipped_filter += 1
                    continue
                if contains_excluded_prompt(text, excluded_prompts):
                    docs_dropped_overlap += 1
                    continue

                ids = tokenizer.encode(text).ids
                if not ids:
                    docs_skipped_filter += 1
                    continue
                if max(ids) > UINT16_MAX:
                    raise ValueError(
                        f"Token ID {max(ids)} exceeds uint16 max ({UINT16_MAX})"
                    )

                if is_heldout_doc(text, heldout_pct):
                    if heldout_tokens < target_heldout_tokens:
                        heldout_buf.extend(ids)
                        heldout_tokens += len(ids)
                        heldout_docs += 1
                        if len(heldout_buf) >= flush_threshold:
                            _flush(heldout_buf, f_held)
                    continue

                if train_tokens < target_train_tokens:
                    remaining = target_train_tokens - train_tokens
                    take = ids if len(ids) <= remaining else ids[:remaining]
                    train_buf.extend(take)
                    train_tokens += len(take)
                    train_docs += 1
                    if len(train_buf) >= flush_threshold:
                        _flush(train_buf, f_train)

                if log_every_docs > 0 and docs_seen % log_every_docs == 0:
                    print(
                        f"[{spec.name}] docs={docs_seen} train_tok={train_tokens}/{target_train_tokens} "
                        f"heldout_tok={heldout_tokens}/{target_heldout_tokens} "
                        f"overlap_drop={docs_dropped_overlap}",
                        flush=True,
                    )

                if (
                    train_tokens >= target_train_tokens
                    and heldout_tokens >= target_heldout_tokens
                ):
                    break

            _flush(train_buf, f_train)
            _flush(heldout_buf, f_held)
    finally:
        close_fn = getattr(row_iter, "close", None)
        if callable(close_fn):
            close_fn()
        del row_iter, ds
        gc.collect()

    result = {
        "name": spec.name,
        "repo": spec.repo,
        "config": spec.config,
        "split": spec.split,
        "license": spec.license,
        "url": spec.url,
        "date_verified": spec.date_verified,
        "docs_seen": docs_seen,
        "docs_skipped_filter": docs_skipped_filter,
        "docs_dropped_overlap": docs_dropped_overlap,
        "train_docs": train_docs,
        "heldout_docs": heldout_docs,
        "train_tokens": train_tokens,
        "heldout_tokens": heldout_tokens,
        "train_bin_sha256": sha256_file(train_bin_out),
        "heldout_bin_sha256": sha256_file(heldout_bin_out),
    }
    if skip_docs > 0:
        result["skipped_docs"] = skip_docs
    return result


def _copy_local_prose_slice(
    src_bin: Path,
    dst_bin: Path,
    *,
    max_tokens: int,
    tokenizer_vocab_size: int,
) -> dict[str, Any]:
    assert_not_locked_path(src_bin)
    if not src_bin.is_file():
        raise FileNotFoundError(f"Missing local prose bin: {src_bin}")
    size_bytes = src_bin.stat().st_size
    if size_bytes % 2 != 0:
        raise ValueError(f"Odd byte size in uint16 file: {src_bin}")
    avail_tokens = size_bytes // 2
    take_tokens = avail_tokens if max_tokens <= 0 else min(avail_tokens, max_tokens)
    src_mm = np.memmap(src_bin, dtype=np.uint16, mode="r", shape=(avail_tokens,))
    head_max = int(np.max(src_mm[: min(4096, take_tokens)])) if take_tokens > 0 else 0
    if head_max >= tokenizer_vocab_size:
        raise ValueError(
            f"Token ID {head_max} in {src_bin} exceeds vocab_size={tokenizer_vocab_size}"
        )
    if take_tokens == avail_tokens:
        shutil.copyfile(src_bin, dst_bin)
    else:
        with dst_bin.open("wb") as handle:
            step = 1_000_000
            for start in range(0, take_tokens, step):
                end = min(take_tokens, start + step)
                handle.write(np.asarray(src_mm[start:end], dtype=np.uint16).tobytes())
    return {
        "name": "fineweb_edu_local",
        "source_path": str(src_bin),
        "source_sha256": sha256_file(src_bin),
        "license": "odc-by",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "date_verified": DATE_VERIFIED,
        "tokens": take_tokens,
        "out_sha256": sha256_file(dst_bin),
    }


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe-tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-prose-train", type=Path, default=None)
    parser.add_argument("--local-prose-heldout", type=Path, default=None)
    parser.add_argument("--local-prose-tokens", type=int, default=165_000_000)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="SOURCE=TARGET_TRAIN_TOKENS (repeatable). Allowed: "
        + ", ".join(sorted(VERIFIED_SOURCES)),
    )
    parser.add_argument(
        "--skip-docs",
        action="append",
        default=[],
        help="SOURCE=N (repeatable). Skip the first N raw documents from SOURCE.",
    )
    parser.add_argument("--heldout-pct", type=float, default=2.0)
    parser.add_argument("--max-heldout-tokens-per-source", type=int, default=2_000_000)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--max-tokens-per-shard", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260402)
    parser.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--keep-source-bins", action="store_true")
    parser.add_argument("--log-every-docs", type=int, default=5000)
    args = parser.parse_args()

    assert_not_locked_path(args.bpe_tokenizer)
    assert_not_locked_path(args.out_dir)
    if args.local_prose_train is not None:
        assert_not_locked_path(args.local_prose_train)
    if args.local_prose_heldout is not None:
        assert_not_locked_path(args.local_prose_heldout)

    tokenizer = Tokenizer.from_file(str(args.bpe_tokenizer))
    vocab_size = int(tokenizer.get_vocab_size())
    if vocab_size > UINT16_MAX + 1:
        raise ValueError(
            f"Tokenizer vocab_size={vocab_size} exceeds uint16 capacity ({UINT16_MAX + 1})"
        )

    budgets = [parse_source_budget(raw) for raw in args.source]
    skip_docs_map = parse_skip_docs(args.skip_docs)
    if args.max_tokens_per_shard is not None and args.max_tokens_per_shard <= 0:
        raise ValueError(
            f"--max-tokens-per-shard must be > 0, got {args.max_tokens_per_shard}"
        )
    if not budgets and args.local_prose_train is None:
        raise ValueError("Provide at least one --source or --local-prose-train")

    excluded_prompts: set[str] = set()
    exclude_manifest: list[dict[str, Any]] = []
    for ex_path in args.exclude_jsonl:
        prompts = load_excluded_prompts(ex_path)
        excluded_prompts.update(prompts)
        exclude_manifest.append(
            {
                "path": str(ex_path),
                "sha256": sha256_file(ex_path),
                "prompts_loaded": len(prompts),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "_sources_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    source_train_bins: dict[str, Path] = {}
    sources_manifest: list[dict[str, Any]] = []

    if args.local_prose_train is not None:
        prose_train_dst = tmp_dir / "fineweb_edu_local.train.bin"
        meta = _copy_local_prose_slice(
            args.local_prose_train,
            prose_train_dst,
            max_tokens=args.local_prose_tokens,
            tokenizer_vocab_size=vocab_size,
        )
        source_train_bins["fineweb_edu_local"] = prose_train_dst
        if args.local_prose_heldout is not None:
            prose_held_dst = args.out_dir / "heldout_fineweb_edu.bin"
            held_meta = _copy_local_prose_slice(
                args.local_prose_heldout,
                prose_held_dst,
                max_tokens=0,
                tokenizer_vocab_size=vocab_size,
            )
            meta["heldout_tokens"] = held_meta["tokens"]
            meta["heldout_bin_sha256"] = held_meta["out_sha256"]
        sources_manifest.append(meta)
        print(
            f"[fineweb_edu_local] train_tok={meta['tokens']} "
            f"heldout_tok={meta.get('heldout_tokens', 0)}",
            flush=True,
        )

    for name, target_tokens in budgets:
        if target_tokens == 0:
            continue
        spec = VERIFIED_SOURCES[name]
        tr_bin = tmp_dir / f"{name}.train.bin"
        he_bin = args.out_dir / f"heldout_{name}.bin"
        per_src_held_cap = (
            min(args.max_heldout_tokens_per_source, max(20_000, target_tokens // 10))
            if args.heldout_pct > 0.0
            else 0
        )
        info = _stream_source_to_bins(
            spec,
            tokenizer=tokenizer,
            target_train_tokens=target_tokens,
            train_bin_out=tr_bin,
            heldout_bin_out=he_bin,
            heldout_pct=args.heldout_pct,
            excluded_prompts=excluded_prompts,
            max_heldout_tokens=per_src_held_cap,
            skip_docs=skip_docs_map.get(name, 0),
            log_every_docs=args.log_every_docs,
        )
        source_train_bins[name] = tr_bin
        sources_manifest.append(info)
        print(
            f"[{name}] done: train_tok={info['train_tokens']} heldout_tok={info['heldout_tokens']} "
            f"overlap_drop={info['docs_dropped_overlap']} sha={info['train_bin_sha256'][:12]}",
            flush=True,
        )

    if args.max_tokens_per_shard is None:
        out_train_bin = args.out_dir / "train.bin"
        mix_stats = mix_token_arrays_shuffled(
            source_train_bins,
            out_train_bin,
            block_size=args.block_size,
            seed=args.seed,
        )
    else:
        out_train_dir = args.out_dir / "train"
        mix_stats = mix_token_arrays_shuffled(
            source_train_bins,
            out_train_dir,
            block_size=args.block_size,
            seed=args.seed,
            max_tokens_per_shard=args.max_tokens_per_shard,
        )
    if not args.keep_source_bins:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest: dict[str, Any] = {
        "builder": "build_orbit_cot_corpus.py",
        "date_verified": DATE_VERIFIED,
        "tokenizer_path": str(args.bpe_tokenizer),
        "tokenizer_sha256": sha256_file(args.bpe_tokenizer),
        "vocab_size": vocab_size,
        "heldout_pct": args.heldout_pct,
        "exclude_files": exclude_manifest,
        "sources": sources_manifest,
        "mix": mix_stats,
    }
    if args.max_tokens_per_shard is None:
        out_train_bin = args.out_dir / "train.bin"
        manifest["train_bin"] = str(out_train_bin)
        manifest["train_bin_sha256"] = sha256_file(out_train_bin)
        manifest["train_bin_bytes"] = out_train_bin.stat().st_size
        summary_target = (
            f"{out_train_bin} ({mix_stats['total_tokens']} tokens, "
            f"sha256={manifest['train_bin_sha256'][:12]})"
        )
    else:
        shards_meta = mix_stats["shards"]
        manifest["train_dir"] = str(args.out_dir / "train")
        manifest["max_tokens_per_shard"] = args.max_tokens_per_shard
        manifest["shards"] = shards_meta
        manifest["total_tokens"] = mix_stats["total_tokens"]
        manifest["total_bytes"] = sum(int(s["bytes"]) for s in shards_meta)
        summary_target = (
            f"{manifest['train_dir']} ({len(shards_meta)} shards, "
            f"{mix_stats['total_tokens']} tokens)"
        )

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_target} and {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
