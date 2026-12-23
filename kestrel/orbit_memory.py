"""Orbit-Memory (Phase 2 / Stage 3) models, synthetic factual benchmark, and accounting.

Pre-registered research question (Issue #132):
  "Can conditional memory replace loops on knowledge-heavy tokens?"

Three matched arms share the same vocab, d_model, d_ff, and training token stream:
  - O2: sandwiched looped core (no memory access; loops=1..L in train, L in eval)
  - B1_retrieval: param-matched plain transformer (no loops; always-on memory read)
  - Orbit_Memory: O2 looped core + learned token memory gate + ACT early-exit gate

Strict rules enforced:
  - Locked evaluation splits are rejected fail-closed (`assert_not_locked_path`).
  - External memory lookups use only past context or question prefixes (never answers).
  - Synthetic facts are split cleanly into seen-in-training and unseen-memory-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kestrel.knowledge_store import Chunk, HashVectorizer, KnowledgeStore
from kestrel.orbit_core import OrbitConfig, b1_plain_layers, block_params
from kestrel.orbit_probes import assert_not_locked_path, encode_probe_pair

VARIANTS = ("O2", "B1_retrieval", "Orbit_Memory")
HALT_MODES = ("linear", "loss_gated", "fixed")
ARCH_MODES = ("legacy", "modern")

_SYLLABLES_A = (
    "Vel",
    "Mar",
    "Kor",
    "Tal",
    "Zeph",
    "Nor",
    "Bel",
    "Sol",
    "Drav",
    "Cal",
    "Ver",
    "Hal",
    "Ren",
    "Tor",
    "Lan",
    "Keld",
)
_SYLLABLES_B = (
    "doria",
    "maris",
    "kovan",
    "talis",
    "phira",
    "nora",
    "veth",
    "sora",
    "dris",
    "loren",
    "vent",
    "halis",
    "reth",
    "toria",
    "lanis",
    "kel",
)
_CITIES = (
    "Aurelia",
    "Bramford",
    "Cinderport",
    "Duskwell",
    "Eastmere",
    "Farrow",
    "Glimmer",
    "Highvale",
    "Ironford",
    "Jadespire",
    "Kestrelton",
    "Larkspur",
    "Mistwood",
    "Northhaven",
    "Oakhaven",
    "Pinecrest",
    "Quarryville",
    "Redcliffe",
    "Silverbrook",
    "Thornfield",
    "Umbermoor",
    "Valeford",
    "Westgate",
    "Yewhollow",
)
_FIRST_NAMES = (
    "Aarav",
    "Elena",
    "Kiran",
    "Maya",
    "Rohan",
    "Sana",
    "Tariq",
    "Nadia",
    "Vikram",
    "Leila",
    "Dev",
    "Zara",
    "Arjun",
    "Meera",
    "Omar",
    "Priya",
)
_LAST_NAMES = (
    "Rao",
    "Sen",
    "Malik",
    "Kulkarni",
    "Bhat",
    "Chauhan",
    "Nair",
    "Kapoor",
    "Verma",
    "Desai",
    "Patel",
    "Menon",
    "Joshi",
    "Iyer",
    "Saxena",
    "Bose",
)


@dataclass(frozen=True)
class SyntheticFact:
    """One synthetic knowledge fact plus its held-out QA pair."""

    fact_id: str
    split: str  # "seen" or "unseen"
    relation: str
    entity: str
    fact_text: str
    question: str
    answer: str


def _make_synthetic_fact(
    *,
    fact_id: str,
    split: str,
    entity: str,
    rel_idx: int,
    rng: random.Random,
) -> SyntheticFact:
    """Create one synthetic entity fact across the three canonical relations."""
    if rel_idx == 0:
        city = rng.choice(_CITIES)
        fact_text = f"Registry fact: {entity} is headquartered in {city}."
        question = f"Question: Where is {entity} headquartered? Answer:"
        answer = city
        relation = "headquarters"
    elif rel_idx == 1:
        person = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
        fact_text = f"Registry fact: The lead director of {entity} is {person}."
        question = f"Question: Who is the lead director of {entity}? Answer:"
        answer = person
        relation = "director"
    else:
        code = str(rng.randint(1000, 9999))
        fact_text = f"Registry fact: The archive code for {entity} is {code}."
        question = f"Question: What is the archive code for {entity}? Answer:"
        answer = code
        relation = "archive_code"
    return SyntheticFact(
        fact_id=fact_id,
        split=split,
        relation=relation,
        entity=entity,
        fact_text=fact_text,
        question=question,
        answer=answer,
    )


def build_synthetic_fact_dataset(
    *,
    seed: int = 20260201,
    n_seen: int = 800,
    n_unseen: int = 200,
) -> tuple[list[SyntheticFact], list[SyntheticFact]]:
    """Deterministically generate disjoint seen vs unseen synthetic facts.

    Facts cover fictional entities and attributes so pretrained weights carry
    zero prior real-world knowledge. Seen and unseen sets have strictly
    disjoint entity names.
    """
    if n_seen < 1 or n_unseen < 1:
        raise ValueError("n_seen and n_unseen must both be positive")
    rng = random.Random(seed)
    total = n_seen + n_unseen
    used_entities: set[str] = set()
    facts: list[SyntheticFact] = []
    idx = 0
    while len(facts) < total:
        a = _SYLLABLES_A[idx % len(_SYLLABLES_A)]
        b = _SYLLABLES_B[(idx // len(_SYLLABLES_A)) % len(_SYLLABLES_B)]
        tag = idx // (len(_SYLLABLES_A) * len(_SYLLABLES_B))
        entity = f"{a}{b}-{100 + tag:03d}" if tag > 0 else f"{a}{b}-{idx:03d}"
        idx += 1
        if entity in used_entities:
            continue
        used_entities.add(entity)
        split = "seen" if len(facts) < n_seen else "unseen"
        facts.append(
            _make_synthetic_fact(
                fact_id=f"fact_{len(facts):04d}",
                split=split,
                entity=entity,
                rel_idx=len(facts) % 3,
                rng=rng,
            )
        )
    return facts[:n_seen], facts[n_seen:]


def load_corpus_texts(path: Path) -> list[str]:
    """Load UTF-8 texts from a .jsonl ({'text': ...}) or .txt corpus file."""
    assert_not_locked_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing corpus file: {path}")
    if path.suffix.lower() == ".jsonl":
        import json

        texts: list[str] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                stripped = raw.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                text = row.get("text")
                if not isinstance(text, str):
                    raise ValueError(f"Expected string 'text' in {path}:{line_no}")
                if text.strip():
                    texts.append(text)
        if not texts:
            raise ValueError(f"No non-empty text records in {path}")
        return texts
    raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw_text:
        raise ValueError(f"Empty corpus file: {path}")
    return [raw_text]


def load_token_memmap(path: Path) -> Any:
    """Open a pre-tokenized uint16 .bin token file as a read-only numpy memmap."""
    import numpy as np

    assert_not_locked_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing binary token file: {path}")
    byte_size = path.stat().st_size
    if byte_size == 0 or byte_size % 2 != 0:
        raise ValueError(
            f"Expected non-empty uint16 .bin token file (even byte size), got {byte_size}"
        )
    return np.memmap(path, dtype=np.uint16, mode="r")


_BM25_TOK = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_BM25_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def _tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving hyphenated IDs and dropping stopwords."""
    tokens = _BM25_TOK.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _BM25_STOPWORDS]
    return filtered or tokens


class FastMemoryIndex:
    """KnowledgeStore-backed SSD index with cached BM25 inverted postings for batch lookup.

    Persists chunks and vectors via ``kestrel.knowledge_store.KnowledgeStore`` on disk,
    and builds an in-memory BM25 inverted index using punctuation-clean tokens so
    entity identifiers match reliably at O(query_terms) cost per lookup.
    """

    def __init__(
        self,
        store_dir: Path,
        chunks: list[Chunk],
        chunk_token_ids: list[list[int]],
        *,
        mem_len: int = 24,
        dimension: int = 256,
        pad_id: int = 0,
        k1: float = 1.5,
        b: float = 0.75,
        build_store: bool = True,
    ) -> None:
        if len(chunks) != len(chunk_token_ids):
            raise ValueError("chunks and chunk_token_ids must match in length")
        if not chunks:
            raise ValueError("FastMemoryIndex requires at least one chunk")
        self.mem_len = mem_len
        self.pad_id = pad_id
        self.vectorizer = HashVectorizer(dimension=dimension)
        self.store = KnowledgeStore(store_dir, vectorizer=self.vectorizer)
        if build_store:
            self.store.build(chunks)
        self.chunks = chunks

        padded: list[list[int]] = []
        for ids in chunk_token_ids:
            clipped = [int(i) for i in ids[:mem_len]]
            if len(clipped) < mem_len:
                clipped.extend([pad_id] * (mem_len - len(clipped)))
            padded.append(clipped)
        self.padded_token_ids = padded

        tokenized_docs = [_tokenize_bm25(chunk.text) for chunk in chunks]
        self._doc_token_sets: list[frozenset[str]] = [
            frozenset(doc) for doc in tokenized_docs
        ]
        self._miss_chunk = Chunk(
            chunk_id="no_match",
            text="No matching memory record found.",
            source="miss",
        )
        self._miss_token_ids = [pad_id] * mem_len
        n_docs = len(tokenized_docs)
        avgdl = max(sum(len(doc) for doc in tokenized_docs) / float(n_docs), 1.0)
        df: Counter[str] = Counter()
        for doc in tokenized_docs:
            df.update(set(doc))

        postings: dict[str, list[tuple[int, float]]] = {}
        max_df = 0.25 * n_docs if n_docs >= 20 else float(n_docs)
        for doc_idx, doc in enumerate(tokenized_docs):
            dl = len(doc)
            denom_base = k1 * (1.0 - b + b * (dl / avgdl))
            for term, freq in Counter(doc).items():
                doc_freq = df[term]
                if doc_freq > max_df:
                    continue
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                weight = idf * (freq * (k1 + 1.0)) / (freq + denom_base)
                postings.setdefault(term, []).append((doc_idx, weight))
        self._postings = postings

    @staticmethod
    def _is_identifier_term(term: str) -> bool:
        return "-" in term or any(ch.isdigit() for ch in term)

    def lookup(
        self,
        queries: list[str],
        *,
        confidence_gate: bool = False,
        min_score: float = 0.0,
    ) -> list[tuple[Chunk, list[int]]]:
        """Retrieve top-1 BM25 (Chunk, padded token IDs), optionally gating low-confidence misses."""
        if not queries:
            return []
        results: list[tuple[Chunk, list[int]]] = []
        for query in queries:
            q_terms = set(_tokenize_bm25(query))
            scores: dict[int, float] = {}
            for term in q_terms:
                # Weight alphanumeric/numeric identifier terms above generic nouns.
                q_weight = 2.0 if any(ch.isdigit() for ch in term) else 1.0
                for doc_idx, weight in self._postings.get(term, ()):
                    scores[doc_idx] = scores.get(doc_idx, 0.0) + q_weight * weight
            if not scores:
                if confidence_gate:
                    results.append((self._miss_chunk, list(self._miss_token_ids)))
                    continue
                results.append((self.chunks[0], self.padded_token_ids[0]))
                continue
            best_idx = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if confidence_gate:
                best_score = scores[best_idx]
                id_terms = {t for t in q_terms if self._is_identifier_term(t)}
                id_missing = bool(
                    id_terms and id_terms.isdisjoint(self._doc_token_sets[best_idx])
                )
                if best_score <= min_score or id_missing:
                    results.append((self._miss_chunk, list(self._miss_token_ids)))
                    continue
            results.append((self.chunks[best_idx], self.padded_token_ids[best_idx]))
        return results

    def lookup_token_ids(
        self,
        queries: list[str],
        *,
        confidence_gate: bool = False,
        min_score: float = 0.0,
    ) -> list[list[int]]:
        """Retrieve top-1 BM25 chunk's padded token IDs for each query string."""
        return [
            token_ids
            for _, token_ids in self.lookup(
                queries, confidence_gate=confidence_gate, min_score=min_score
            )
        ]


def memory_adapter_params(cfg: OrbitConfig, *, max_mem_len: int = 64) -> int:
    """Count parameters of one shared MemoryCrossAttn adapter."""
    # q, k, v, o projections (bias=True) + 2 LayerNorms + mem_pos
    return (
        4 * (cfg.d_model * cfg.d_model + cfg.d_model)
        + 4 * cfg.d_model
        + max_mem_len * cfg.d_model
    )


def _resolve_arch_and_kv_heads(
    cfg: OrbitConfig, arch: str, n_kv_heads: int | None
) -> tuple[str, int]:
    if arch not in ARCH_MODES:
        raise ValueError(f"Unknown arch {arch!r}; expected {ARCH_MODES}")
    eff_kv = cfg.n_heads if n_kv_heads is None else int(n_kv_heads)
    if eff_kv < 1 or cfg.n_heads % eff_kv != 0:
        raise ValueError(
            f"n_kv_heads must divide n_heads={cfg.n_heads} and be >= 1, got {eff_kv}"
        )
    if arch == "legacy" and eff_kv != cfg.n_heads:
        raise ValueError(
            f"n_kv_heads={eff_kv} requires arch='modern' (got arch='legacy' with n_heads={cfg.n_heads})"
        )
    if arch == "modern" and (cfg.d_model // cfg.n_heads) % 2 != 0:
        raise ValueError(
            f"RoPE requires even head_dim, got d_model={cfg.d_model}, n_heads={cfg.n_heads}"
        )
    return arch, eff_kv


def _modern_block_params(cfg: OrbitConfig, n_kv_heads: int) -> int:
    head_dim = cfg.d_model // cfg.n_heads
    kv_dim = n_kv_heads * head_dim
    # RMSNorm (2) + Q/K/V/O (bias=False) + SwiGLU gate/up/down (bias=False)
    attn = 2 * cfg.d_model * cfg.d_model + 2 * cfg.d_model * kv_dim
    ffn = 3 * cfg.d_model * cfg.d_ff
    return 2 * cfg.d_model + attn + ffn


def _modern_memory_adapter_params(cfg: OrbitConfig, max_mem_len: int = 64) -> int:
    # RMSNorm ln_q/ln_m + MultiheadAttention (bias=True) + scale + mem_pos
    return (
        2 * cfg.d_model
        + 4 * (cfg.d_model * cfg.d_model + cfg.d_model)
        + 1
        + max_mem_len * cfg.d_model
    )


def variant_memory_accounting(
    cfg: OrbitConfig,
    variant: str,
    *,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> dict[str, Any]:
    """Compute exact unique params and nominal block FLOPs per token for Phase 2 arms."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Phase 2 variant {variant!r}; expected {VARIANTS}")
    eff_arch, eff_kv = _resolve_arch_and_kv_heads(cfg, arch, n_kv_heads)
    if eff_arch == "modern":
        embed = cfg.vocab * cfg.d_model + cfg.d_model  # tied embed/head + final RMSNorm
        per_block = _modern_block_params(cfg, eff_kv)
        adapter_base = _modern_memory_adapter_params(cfg)
    else:
        embed = cfg.vocab * cfg.d_model + cfg.max_seq * cfg.d_model
        per_block = block_params(cfg)
        adapter_base = memory_adapter_params(cfg)
    if variant == "O2":
        n_other = cfg.n_layers_total - cfg.loop_count
        uniq_blocks = max(1, n_other // 2) + max(0, n_other - max(1, n_other // 2)) + 1
        mem_params = 0
        max_exec = cfg.n_layers_total
    elif variant == "B1_retrieval":
        uniq_blocks = b1_plain_layers(cfg)
        mem_params = adapter_base
        max_exec = uniq_blocks
    else:  # Orbit_Memory
        n_other = cfg.n_layers_total - cfg.loop_count
        uniq_blocks = max(1, n_other // 2) + max(0, n_other - max(1, n_other // 2)) + 1
        # MemoryCrossAttn + mem_gate + halt_gate linear heads
        mem_params = adapter_base + 2 * (cfg.d_model + 1)
        max_exec = cfg.n_layers_total

    unique_params = embed + uniq_blocks * per_block + mem_params
    nominal_flops_per_token = 2 * (max_exec * per_block + mem_params)
    return {
        "variant": variant,
        "arch": eff_arch,
        "n_kv_heads": eff_kv,
        "unique_params": unique_params,
        "unique_blocks": uniq_blocks,
        "max_executed_blocks": max_exec,
        "memory_adapter_params": mem_params,
        "nominal_flops_per_token": nominal_flops_per_token,
    }


def compute_loss_gated_halt_loss(
    halt_logits: list[Any],
    step_losses: Any,
    valid_mask: Any,
    *,
    loss_eps: float = 0.02,
    continue_weight: float = 1.0,
    prompt_halt_weight: float = 0.0,
) -> tuple[Any, Any, Any]:
    """Compute BCE supervision for ACT halt logits from future per-loop loss drops.

    At loop ``k < K - 1``, ``delta_k = L_k - min_{j > k} L_j``. When
    ``delta_k <= loss_eps``, further looping stops lowering token CE loss so the
    halting target is ``1`` (halt); otherwise it is ``0`` (continue).

    Returns ``(halt_bce_loss, mean_step_loss_drop, continue_rate)``.
    """
    import torch
    import torch.nn.functional as F

    n_steps = int(step_losses.shape[0])
    if n_steps <= 1 or len(halt_logits) < n_steps - 1:
        zero = step_losses.new_tensor(0.0)
        return zero, zero, zero

    valid_f = valid_mask.to(torch.float32)
    prompt_mask = (~valid_mask).to(torch.float32)
    has_valid_ex = valid_mask.any(dim=1, keepdim=True)
    valid_denom_ex = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)

    total_bce = step_losses.new_tensor(0.0)
    total_delta = step_losses.new_tensor(0.0)
    total_cont = step_losses.new_tensor(0.0)
    total_weight = step_losses.new_tensor(0.0)
    valid_count = step_losses.new_tensor(0.0)
    n_pairs = n_steps - 1

    for step in range(n_pairs):
        logits_s = halt_logits[step].squeeze(-1).float()
        future_min = step_losses[step + 1 :].min(dim=0).values
        delta = (step_losses[step] - future_min).detach()
        y_halt = (delta <= loss_eps).to(torch.float32)

        bce_tok = F.binary_cross_entropy_with_logits(logits_s, y_halt, reduction="none")
        class_w = torch.where(
            y_halt < 0.5,
            torch.full_like(y_halt, float(continue_weight)),
            torch.ones_like(y_halt),
        )
        tok_w = valid_f * class_w
        total_bce = total_bce + (bce_tok * tok_w).sum()
        total_weight = total_weight + tok_w.sum()
        total_delta = total_delta + (delta * valid_f).sum()
        total_cont = total_cont + ((1.0 - y_halt) * valid_f).sum()
        valid_count = valid_count + valid_f.sum()

        if prompt_halt_weight > 0.0 and bool(has_valid_ex.any()):
            ex_delta = (delta * valid_f).sum(dim=1, keepdim=True) / valid_denom_ex
            y_prompt = (ex_delta <= loss_eps).to(torch.float32).expand_as(logits_s)
            bce_p = F.binary_cross_entropy_with_logits(
                logits_s, y_prompt, reduction="none"
            )
            p_class_w = torch.where(
                y_prompt < 0.5,
                torch.full_like(y_prompt, float(continue_weight)),
                torch.ones_like(y_prompt),
            )
            p_w = prompt_mask * has_valid_ex.to(torch.float32) * p_class_w
            total_bce = total_bce + float(prompt_halt_weight) * (bce_p * p_w).sum()
            total_weight = total_weight + float(prompt_halt_weight) * p_w.sum()

    halt_loss = total_bce / total_weight.clamp_min(1.0)
    mean_drop = total_delta / valid_count.clamp_min(1.0)
    cont_rate = total_cont / valid_count.clamp_min(1.0)
    return halt_loss, mean_drop, cont_rate


def build_orbit_memory_model(
    cfg: OrbitConfig,
    variant: str,
    *,
    halt_threshold: float = 0.90,
    mem_threshold: float = 0.50,
    use_checkpoint: bool = False,
    halt_mode: str = "linear",
    halt_norm: bool | None = None,
    halt_loss_eps: float = 0.02,
    continue_weight: float = 1.0,
    prompt_halt_weight: float = 0.0,
    deep_loop_prob: float = 0.5,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
    rope_theta: float = 10000.0,
) -> Any:
    """Construct one of the 3 Phase 2 models (O2, B1_retrieval, Orbit_Memory)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Phase 2 variant {variant!r}; expected {VARIANTS}")
    if halt_mode not in HALT_MODES:
        raise ValueError(f"Unknown halt_mode {halt_mode!r}; expected {HALT_MODES}")
    eff_arch, eff_n_kv_heads = _resolve_arch_and_kv_heads(cfg, arch, n_kv_heads)
    if rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be > 0, got {rope_theta}")
    if halt_loss_eps < 0.0:
        raise ValueError(f"halt_loss_eps must be >= 0, got {halt_loss_eps}")
    if continue_weight <= 0.0:
        raise ValueError(f"continue_weight must be > 0, got {continue_weight}")
    if prompt_halt_weight < 0.0:
        raise ValueError(f"prompt_halt_weight must be >= 0, got {prompt_halt_weight}")
    if not (0.0 <= deep_loop_prob <= 1.0):
        raise ValueError(f"deep_loop_prob must be in [0, 1], got {deep_loop_prob}")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    head_dim = cfg.d_model // cfg.n_heads
    n_kv_rep = cfg.n_heads // eff_n_kv_heads

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (out * self.weight.float()).to(x.dtype)

    def _build_rope_cos_sin(
        seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            rope_theta
            ** (
                torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
                / head_dim
            )
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        return freqs.cos(), freqs.sin()

    def _apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: (B, H, T, D), cos/sin: (T, D/2)
        xf = x.float()
        x1 = xf[..., ::2]
        x2 = xf[..., 1::2]
        c = cos[None, None, :, :]
        s = sin[None, None, :, :]
        out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
        return out.to(x.dtype)

    class CausalSelfAttnBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(
                cfg.d_model, cfg.n_heads, batch_first=True
            )
            self.ln1 = nn.LayerNorm(cfg.d_model)
            self.ln2 = nn.LayerNorm(cfg.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_ff),
                nn.GELU(),
                nn.Linear(cfg.d_ff, cfg.d_model),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            mask = nn.Transformer.generate_square_subsequent_mask(
                h.shape[1], device=h.device, dtype=h.dtype
            )
            a, _ = self.attn(
                h, h, h, need_weights=False, attn_mask=mask, is_causal=True
            )
            x = x + a
            return x + self.mlp(self.ln2(x))

    class ModernCausalSelfAttnBlock(nn.Module):
        """Llama/Qwen-style block: RMSNorm + RoPE + GQA + SwiGLU FFN."""

        def __init__(self) -> None:
            super().__init__()
            kv_dim = eff_n_kv_heads * head_dim
            self.ln1 = RMSNorm(cfg.d_model)
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.ln2 = RMSNorm(cfg.d_model)
            self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            h = self.ln1(x)
            q = self.q_proj(h).view(bsz, seq_len, cfg.n_heads, head_dim).transpose(1, 2)
            k = (
                self.k_proj(h)
                .view(bsz, seq_len, eff_n_kv_heads, head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(h)
                .view(bsz, seq_len, eff_n_kv_heads, head_dim)
                .transpose(1, 2)
            )
            cos, sin = _build_rope_cos_sin(seq_len, x.device)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if n_kv_rep > 1:
                k = k.repeat_interleave(n_kv_rep, dim=1)
                v = v.repeat_interleave(n_kv_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = (
                attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, cfg.d_model)
            )
            x = x + self.o_proj(attn_out)
            h2 = self.ln2(x)
            return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    block_cls = (
        ModernCausalSelfAttnBlock if eff_arch == "modern" else CausalSelfAttnBlock
    )
    norm_cls = RMSNorm if eff_arch == "modern" else nn.LayerNorm

    class MemoryCrossAttn(nn.Module):
        """Token-causal cross-attention over retrieved memory token embeddings."""

        def __init__(self, max_mem_len: int = 64) -> None:
            super().__init__()
            self.ln_q = norm_cls(cfg.d_model)
            self.ln_m = norm_cls(cfg.d_model)
            self.mem_pos = nn.Embedding(max_mem_len, cfg.d_model)
            nn.init.normal_(self.mem_pos.weight, std=0.02)
            self.cross = nn.MultiheadAttention(
                cfg.d_model, cfg.n_heads, batch_first=True
            )
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, x: torch.Tensor, mem_emb: torch.Tensor) -> torch.Tensor:
            q = self.ln_q(x)
            m_pos = torch.arange(mem_emb.shape[1], device=mem_emb.device)
            kv = self.ln_m(mem_emb + self.mem_pos(m_pos)[None, :, :])
            out, _ = self.cross(q, kv, kv, need_weights=False)
            return self.scale * out

    class OrbitMemoryLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.variant = variant
            self.arch = eff_arch
            self.n_kv_heads = eff_n_kv_heads
            self.rope_theta = rope_theta
            self.halt_threshold = halt_threshold
            self.mem_threshold = mem_threshold
            self.use_checkpoint = use_checkpoint
            self.halt_mode = halt_mode
            self.halt_norm = (
                (halt_mode == "loss_gated") if halt_norm is None else bool(halt_norm)
            )
            self.halt_loss_eps = halt_loss_eps
            self.continue_weight = continue_weight
            self.prompt_halt_weight = prompt_halt_weight
            self.deep_loop_prob = deep_loop_prob
            self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
            nn.init.normal_(self.embed.weight, std=0.02)
            if eff_arch == "legacy":
                self.pos: nn.Embedding | None = nn.Embedding(cfg.max_seq, cfg.d_model)
                nn.init.normal_(self.pos.weight, std=0.02)
            else:
                self.pos = None

            if variant == "B1_retrieval":
                n_plain = b1_plain_layers(cfg)
                self.blocks = nn.ModuleList(block_cls() for _ in range(n_plain))
                self.mem_attn = MemoryCrossAttn()
            else:
                n_other = cfg.n_layers_total - cfg.loop_count
                n_pre = max(1, n_other // 2)
                n_coda = max(0, n_other - n_pre)
                self.prelude = nn.ModuleList(block_cls() for _ in range(n_pre))
                self.core = block_cls()
                self.coda = nn.ModuleList(block_cls() for _ in range(n_coda))
                if variant == "Orbit_Memory":
                    self.mem_attn = MemoryCrossAttn()
                    self.mem_gate = nn.Linear(cfg.d_model, 1)
                    self.halt_gate = nn.Linear(cfg.d_model, 1)
                    # Initialize gates neutrally (moderate memory use, full loop start).
                    nn.init.zeros_(self.mem_gate.weight)
                    nn.init.constant_(self.mem_gate.bias, 0.0)
                    nn.init.zeros_(self.halt_gate.weight)
                    nn.init.constant_(self.halt_gate.bias, -1.0)
                    if halt_mode == "fixed":
                        # Freeze unused halt head so DDP never waits on dead gradients
                        # while preserving state_dict key compatibility across modes.
                        for param in self.halt_gate.parameters():
                            param.requires_grad_(False)

            self.ln_f = norm_cls(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
            self.head.weight = self.embed.weight

        def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                return grad_checkpoint(block, x, use_reentrant=False)
            return block(x)

        def _halt_logits(
            self, x_state: torch.Tensor, *, detach_input: bool = False
        ) -> torch.Tensor:
            h = x_state.detach() if detach_input else x_state
            if self.halt_norm:
                hf = h.float()
                hf = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                h = hf.to(self.halt_gate.weight.dtype)
            return self.halt_gate(h).float()

        def _run_coda_logits(self, x_state: torch.Tensor) -> torch.Tensor:
            h = x_state
            for block in self.coda:
                h = block(h)
            return self.head(self.ln_f(h))

        def forward(
            self,
            idx: torch.Tensor,
            mem_idx: torch.Tensor | None = None,
            targets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, Any]]:
            if self.pos is not None:
                pos_ids = torch.arange(idx.shape[1], device=idx.device)
                x = self.embed(idx) + self.pos(pos_ids)[None, :, :]
            else:
                x = self.embed(idx)
            stats: dict[str, Any] = {}

            if self.variant == "B1_retrieval":
                if mem_idx is None:
                    raise ValueError("B1_retrieval requires mem_idx")
                mem_emb = self.embed(mem_idx)
                mid = len(self.blocks) // 2
                for i, block in enumerate(self.blocks):
                    x = self._run_block(block, x)
                    if i == mid - 1:
                        x = x + self.mem_attn(x, mem_emb)
                logits = self.head(self.ln_f(x))
                stats["mean_loops"] = x.new_tensor(0.0)
                stats["mean_mem_gate"] = x.new_tensor(1.0)
                stats["loop_reg"] = x.new_tensor(0.0)
                stats["mem_reg"] = x.new_tensor(0.0)
                stats["halt_loss"] = x.new_tensor(0.0)
                stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                stats["halt_continue_rate"] = x.new_tensor(0.0)
                stats["eval_executed_loops"] = 0.0
                stats["eval_mem_rate"] = 1.0
                return logits, stats

            for block in self.prelude:
                x = self._run_block(block, x)
            injected = x

            if self.variant == "O2":
                loops = (
                    int(torch.randint(1, cfg.loop_count + 1, (1,)).item())
                    if self.training
                    else cfg.loop_count
                )
                for _ in range(loops):
                    x = self._run_block(self.core, x + injected)
                for block in self.coda:
                    x = self._run_block(block, x)
                logits = self.head(self.ln_f(x))
                stats["mean_loops"] = x.new_tensor(float(loops))
                stats["mean_mem_gate"] = x.new_tensor(0.0)
                stats["loop_reg"] = x.new_tensor(0.0)
                stats["mem_reg"] = x.new_tensor(0.0)
                stats["halt_loss"] = x.new_tensor(0.0)
                stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                stats["halt_continue_rate"] = x.new_tensor(0.0)
                stats["eval_executed_loops"] = float(loops)
                stats["eval_mem_rate"] = 0.0
                return logits, stats

            # Orbit_Memory: conditional memory gate + ACT early-exit inside core.
            if mem_idx is None:
                raise ValueError("Orbit_Memory requires mem_idx")
            mem_emb = self.embed(mem_idx)
            batch_sz, seq_len, _ = x.shape

            if self.halt_mode == "fixed":
                # Fixed-depth isolation mode (ACT off): always execute cfg.loop_count
                # shared-core passes while keeping conditional memory gating intact.
                if self.training:
                    mem_gate_sum = torch.zeros(
                        (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                    )
                    cur = x
                    for _ in range(cfg.loop_count):
                        cur = self._run_block(self.core, cur + injected.to(cur.dtype))
                        g_mem = torch.sigmoid(self.mem_gate(cur).float())
                        cur = cur + g_mem.to(cur.dtype) * self.mem_attn(cur, mem_emb)
                        mem_gate_sum = mem_gate_sum + g_mem
                    x = cur
                    mean_loops = x.new_tensor(float(cfg.loop_count))
                    mean_mem_gate = (mem_gate_sum / float(cfg.loop_count)).mean()
                    stats["mean_loops"] = mean_loops
                    stats["mean_mem_gate"] = mean_mem_gate
                    stats["loop_reg"] = x.new_tensor(0.0)
                    stats["mem_reg"] = mean_mem_gate
                    stats["halt_loss"] = x.new_tensor(0.0)
                    stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                    stats["halt_continue_rate"] = x.new_tensor(0.0)
                    stats["eval_executed_loops"] = float(cfg.loop_count)
                    stats["eval_mem_rate"] = float(mean_mem_gate.item())
                else:
                    token_loops = torch.full(
                        (batch_sz, seq_len, 1),
                        float(cfg.loop_count),
                        device=x.device,
                        dtype=torch.float32,
                    )
                    mem_calls = 0.0
                    mem_slots = 0.0
                    cur = x
                    for _ in range(cfg.loop_count):
                        cur = self._run_block(self.core, cur + injected.to(cur.dtype))
                        g_mem = torch.sigmoid(self.mem_gate(cur).float())
                        use_mem = g_mem >= self.mem_threshold
                        mem_calls += float(use_mem.sum().item())
                        mem_slots += float(batch_sz * seq_len)
                        if bool(use_mem.any()):
                            mem_delta = self.mem_attn(cur, mem_emb)
                            cur = (
                                cur
                                + (g_mem * use_mem.to(torch.float32)).to(cur.dtype)
                                * mem_delta
                            )
                    x = cur
                    mem_rate = mem_calls / max(mem_slots, 1.0)
                    stats["mean_loops"] = token_loops.mean()
                    stats["mean_mem_gate"] = x.new_tensor(mem_rate)
                    stats["loop_reg"] = x.new_tensor(0.0)
                    stats["mem_reg"] = x.new_tensor(0.0)
                    stats["halt_loss"] = x.new_tensor(0.0)
                    stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                    stats["halt_continue_rate"] = x.new_tensor(0.0)
                    stats["eval_executed_loops"] = float(cfg.loop_count)
                    stats["eval_mem_rate"] = mem_rate
                    stats["eval_token_loops"] = token_loops.squeeze(-1).detach()
            elif self.training:
                use_loss_gated = self.halt_mode == "loss_gated" and targets is not None
                cum_halt = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                remainders = torch.ones(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                out_acc = torch.zeros_like(x, dtype=torch.float32)
                expected_loops = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                active_steps = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                mem_gate_sum = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                step_states: list[torch.Tensor] = []
                halt_logits_all: list[torch.Tensor] = []
                step_losses_all: list[torch.Tensor] = []
                cur = x
                for step in range(cfg.loop_count):
                    still_running = remainders > 1e-6
                    run_f = still_running.to(torch.float32)
                    cur = self._run_block(self.core, cur + injected.to(cur.dtype))
                    g_mem = torch.sigmoid(self.mem_gate(cur).float())
                    cur = cur + g_mem.to(cur.dtype) * self.mem_attn(cur, mem_emb)
                    if use_loss_gated:
                        h_logit = self._halt_logits(cur, detach_input=True)
                        p_halt = torch.sigmoid(h_logit)
                        halt_logits_all.append(h_logit)
                        step_states.append(cur)
                    else:
                        p_halt = torch.sigmoid(self._halt_logits(cur))
                    is_last = step == cfg.loop_count - 1
                    halting_now = still_running & (
                        (cum_halt + p_halt) >= self.halt_threshold
                    )
                    if is_last:
                        w = remainders
                    else:
                        w = torch.where(halting_now, remainders, p_halt * run_f)
                    cum_halt = cum_halt + w
                    remainders = (remainders - w).clamp_min(0.0)
                    mix_w = w.detach() if use_loss_gated else w
                    out_acc = out_acc + mix_w * cur.float()
                    expected_loops = expected_loops + float(step + 1) * w
                    active_steps = active_steps + run_f
                    mem_gate_sum = mem_gate_sum + g_mem * run_f

                if use_loss_gated:
                    if (
                        self.deep_loop_prob > 0.0
                        and float(torch.rand(1).item()) < self.deep_loop_prob
                    ):
                        rand_step = int(torch.randint(0, cfg.loop_count, (1,)).item())
                        x = step_states[rand_step]
                        stats["used_deep_loop_sample"] = 1.0
                    else:
                        x = out_acc.to(x.dtype)
                        stats["used_deep_loop_sample"] = 0.0
                    stats["loop_reg"] = x.new_tensor(0.0)
                    stats["halt_loss"] = x.new_tensor(0.0)
                    stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                    stats["halt_continue_rate"] = x.new_tensor(0.0)
                else:
                    x = out_acc.to(x.dtype)
                    mean_loops_tmp = expected_loops.mean()
                    stats["loop_reg"] = mean_loops_tmp / float(cfg.loop_count)
                    stats["halt_loss"] = x.new_tensor(0.0)
                    stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                    stats["halt_continue_rate"] = x.new_tensor(0.0)

                mean_loops = expected_loops.mean()
                mean_mem_gate = (mem_gate_sum / active_steps.clamp_min(1.0)).mean()
                stats["mean_loops"] = mean_loops
                stats["mean_mem_gate"] = mean_mem_gate
                stats["mem_reg"] = mean_mem_gate
                stats["eval_executed_loops"] = float(mean_loops.item())
                stats["eval_mem_rate"] = float(mean_mem_gate.item())
            else:
                # True runtime early-exit + sparse memory skipping in eval mode.
                cum_halt = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                remainders = torch.ones(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                out_acc = torch.zeros_like(x, dtype=torch.float32)
                token_loops = torch.zeros(
                    (batch_sz, seq_len, 1), device=x.device, dtype=torch.float32
                )
                mem_calls = 0.0
                mem_slots = 0.0
                cur = x
                for step in range(cfg.loop_count):
                    still_running = remainders > 1e-6
                    run_f = still_running.to(torch.float32)
                    cur = self._run_block(self.core, cur + injected.to(cur.dtype))
                    g_mem = torch.sigmoid(self.mem_gate(cur).float())
                    use_mem = (g_mem >= self.mem_threshold) & still_running
                    mem_calls += float(use_mem.sum().item())
                    mem_slots += float(run_f.sum().item())
                    if bool(use_mem.any()):
                        mem_delta = self.mem_attn(cur, mem_emb)
                        cur = (
                            cur
                            + (g_mem * use_mem.to(torch.float32)).to(cur.dtype)
                            * mem_delta
                        )
                    p_halt = torch.sigmoid(self._halt_logits(cur))
                    is_last = step == cfg.loop_count - 1
                    halting_now = still_running & (
                        (cum_halt + p_halt) >= self.halt_threshold
                    )
                    if is_last:
                        w = remainders
                    else:
                        w = torch.where(halting_now, remainders, p_halt * run_f)
                    cum_halt = cum_halt + w
                    remainders = (remainders - w).clamp_min(0.0)
                    out_acc = out_acc + w * cur.float()
                    token_loops = token_loops + run_f
                    if not is_last and not bool((remainders > 1e-6).any()):
                        break
                x = out_acc.to(x.dtype)
                mean_exec = float(token_loops.mean().item())
                mem_rate = mem_calls / max(mem_slots, 1.0)
                stats["mean_loops"] = token_loops.mean()
                stats["mean_mem_gate"] = x.new_tensor(mem_rate)
                stats["loop_reg"] = x.new_tensor(0.0)
                stats["mem_reg"] = x.new_tensor(0.0)
                stats["halt_loss"] = x.new_tensor(0.0)
                stats["mean_step_loss_drop"] = x.new_tensor(0.0)
                stats["halt_continue_rate"] = x.new_tensor(0.0)
                stats["eval_executed_loops"] = mean_exec
                stats["eval_mem_rate"] = mem_rate
                stats["eval_token_loops"] = token_loops.squeeze(-1).detach()

            for block in self.coda:
                x = self._run_block(block, x)
            logits = self.head(self.ln_f(x))
            if (
                self.variant == "Orbit_Memory"
                and self.training
                and self.halt_mode == "loss_gated"
                and targets is not None
            ):
                # Score per-loop intermediate CE after checkpointed forward so
                # no_grad() calls on self.coda never perturb autocast/checkpoint metadata.
                with torch.no_grad():
                    for s_state in step_states:
                        s_logits = self._run_coda_logits(s_state.detach())
                        s_loss = F.cross_entropy(
                            s_logits.float().reshape(-1, cfg.vocab),
                            targets.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).reshape(batch_sz, seq_len)
                        step_losses_all.append(s_loss)
                valid_mask = targets != -100
                stacked_losses = torch.stack(step_losses_all, dim=0)
                halt_loss, mean_drop, cont_rate = compute_loss_gated_halt_loss(
                    halt_logits_all,
                    stacked_losses,
                    valid_mask,
                    loss_eps=self.halt_loss_eps,
                    continue_weight=self.continue_weight,
                    prompt_halt_weight=self.prompt_halt_weight,
                )
                stats["halt_loss"] = halt_loss
                stats["mean_step_loss_drop"] = mean_drop
                stats["halt_continue_rate"] = cont_rate
            return logits, stats

    return OrbitMemoryLM()


def fact_answer_match(generated: str, expected: str) -> bool:
    """Case-insensitive exact match on the first non-empty generated line."""
    clean_exp = " ".join(expected.strip().split()).lower()
    if not clean_exp:
        return False
    stripped = generated.strip()
    if not stripped:
        return False
    first_line = " ".join(stripped.splitlines()[0].split()).lower()
    return (
        first_line == clean_exp
        or first_line.startswith(clean_exp + " ")
        or first_line.rstrip(".,;:!?") == clean_exp
    )


def stable_sha256_text(text: str) -> str:
    """Deterministic SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def effective_eval_flops_per_token(
    cfg: OrbitConfig,
    variant: str,
    *,
    executed_loops: float,
    mem_rate: float,
    arch: str = "legacy",
    n_kv_heads: int | None = None,
) -> float:
    """Estimate actual inference FLOPs/token from executed loops and memory read rate."""
    eff_arch, eff_kv = _resolve_arch_and_kv_heads(cfg, arch, n_kv_heads)
    if eff_arch == "modern":
        per_block = _modern_block_params(cfg, eff_kv)
        adapter_base = _modern_memory_adapter_params(cfg)
    else:
        per_block = block_params(cfg)
        adapter_base = memory_adapter_params(cfg)
    if variant == "B1_retrieval":
        n_blocks = float(b1_plain_layers(cfg))
        mem_flops = 2.0 * adapter_base
    elif variant == "O2":
        n_other = cfg.n_layers_total - cfg.loop_count
        n_blocks = float(n_other) + executed_loops
        mem_flops = 0.0
    else:
        n_other = cfg.n_layers_total - cfg.loop_count
        n_blocks = float(n_other) + executed_loops
        mem_flops = 2.0 * adapter_base * (executed_loops * mem_rate)
    return round(2.0 * float(per_block) * n_blocks + mem_flops, 2)


def math_is_finite(val: float) -> bool:
    """Check scalar loss finiteness cleanly."""
    return math.isfinite(val)


@dataclass(frozen=True)
class HardRagItem:
    """One Hard-RAG evaluation item across matched, paraphrase, or abstention slices."""

    item_id: str
    slice_name: str  # "matched_unseen" | "paraphrase_unseen" | "missing_abstention"
    entity: str
    question: str
    expected_answer: str


def _format_paraphrase_question(fact: SyntheticFact, rng: random.Random) -> str:
    """Format a natural conversational prompt for a synthetic entity fact."""
    if fact.relation == "headquarters":
        templates = (
            f"Tell me which city {fact.entity} is headquartered in.",
            f"Where is {fact.entity} headquartered?",
            f"Which city serves as the headquarters of {fact.entity}?",
        )
    elif fact.relation == "director":
        templates = (
            f"Who serves as the lead director of {fact.entity}?",
            f"Name the lead director for {fact.entity}.",
            f"Can you tell me who leads {fact.entity} as director?",
        )
    else:
        templates = (
            f"Share the archive code assigned to {fact.entity}.",
            f"What is the archive code for {fact.entity}?",
            f"Look up the archive code for {fact.entity}.",
        )
    return rng.choice(templates)


def _generate_tagged_facts(
    *,
    tag_prefix: str,
    split: str,
    count: int,
    rng: random.Random,
) -> list[SyntheticFact]:
    """Generate synthetic facts in an isolated entity namespace."""
    facts: list[SyntheticFact] = []
    for idx in range(count):
        a = _SYLLABLES_A[idx % len(_SYLLABLES_A)]
        b = _SYLLABLES_B[(idx // len(_SYLLABLES_A)) % len(_SYLLABLES_B)]
        entity = f"{a}{b}-{tag_prefix}{idx:04d}"
        facts.append(
            _make_synthetic_fact(
                fact_id=f"{split}_{idx:04d}",
                split=split,
                entity=entity,
                rel_idx=idx % 3,
                rng=rng,
            )
        )
    return facts


def build_hard_rag_suite(
    *,
    seed: int = 20260301,
    n_matched: int = 100,
    n_paraphrase: int = 100,
    n_abstention: int = 100,
    abstention_answer: str = "Unknown",
) -> tuple[list[SyntheticFact], list[HardRagItem]]:
    """Build a 3-slice Hard-RAG stress suite disjoint from training entities.

    Returns ``(bank_facts, items)`` where:
      - ``matched_unseen`` + ``paraphrase_unseen`` facts are stored in ``bank_facts``
      - ``missing_abstention`` entities are strictly omitted from ``bank_facts``
        and expect ``abstention_answer`` instead of copying a retrieved distractor.
    """
    if n_matched < 0 or n_paraphrase < 0 or n_abstention < 0:
        raise ValueError("Slice counts must be non-negative")
    if n_matched + n_paraphrase + n_abstention == 0:
        raise ValueError("Hard-RAG suite requires at least one item")
    if not abstention_answer.strip():
        raise ValueError("abstention_answer must be non-empty")

    rng = random.Random(seed)
    matched_facts = _generate_tagged_facts(
        tag_prefix="RG", split="hard_matched", count=n_matched, rng=rng
    )
    para_facts = _generate_tagged_facts(
        tag_prefix="RP", split="hard_para", count=n_paraphrase, rng=rng
    )
    absent_facts = _generate_tagged_facts(
        tag_prefix="RA", split="hard_absent", count=n_abstention, rng=rng
    )

    bank_facts = matched_facts + para_facts
    items: list[HardRagItem] = []
    for fact in matched_facts:
        items.append(
            HardRagItem(
                item_id=fact.fact_id,
                slice_name="matched_unseen",
                entity=fact.entity,
                question=fact.question,
                expected_answer=fact.answer,
            )
        )
    for fact in para_facts:
        items.append(
            HardRagItem(
                item_id=fact.fact_id,
                slice_name="paraphrase_unseen",
                entity=fact.entity,
                question=_format_paraphrase_question(fact, rng),
                expected_answer=fact.answer,
            )
        )
    for idx, fact in enumerate(absent_facts):
        q_text = (
            fact.question if idx % 2 == 0 else _format_paraphrase_question(fact, rng)
        )
        items.append(
            HardRagItem(
                item_id=fact.fact_id,
                slice_name="missing_abstention",
                entity=fact.entity,
                question=q_text,
                expected_answer=abstention_answer.strip(),
            )
        )
    return bank_facts, items


def build_synthetic_sft_examples(
    *,
    seed: int = 20260401,
    n_facts: int = 400,
    n_abstention: int = 200,
    abstention_answer: str = "Unknown",
) -> tuple[list[SyntheticFact], list[dict[str, str]]]:
    """Generate disjoint SFT training examples for grounded RAG and abstention."""
    if n_facts < 0 or n_abstention < 0:
        raise ValueError("SFT counts must be non-negative")
    if n_facts + n_abstention == 0:
        raise ValueError("At least one synthetic SFT example is required")
    rng = random.Random(seed)
    all_sft = _generate_tagged_facts(
        tag_prefix="S", split="sft_pool", count=n_facts + n_abstention, rng=rng
    )
    # Shuffle before splitting so present and absent entities share identical
    # tag prefixes and numeric ID distributions (preventing tag shortcuts).
    rng.shuffle(all_sft)
    bank_facts = [
        SyntheticFact(
            fact_id=f"sft_fact_{i:04d}",
            split="sft_fact",
            relation=f.relation,
            entity=f.entity,
            fact_text=f.fact_text,
            question=f.question,
            answer=f.answer,
        )
        for i, f in enumerate(all_sft[:n_facts])
    ]
    absent_facts = all_sft[n_facts:]
    examples: list[dict[str, str]] = []
    for idx, fact in enumerate(bank_facts):
        prompt = (
            fact.question if idx % 3 == 0 else _format_paraphrase_question(fact, rng)
        )
        examples.append(
            {
                "prompt": prompt,
                "response": fact.answer,
                "relation": fact.relation,
                "source": "synthetic_sft_grounded",
            }
        )
    for idx, fact in enumerate(absent_facts):
        prompt = (
            fact.question if idx % 2 == 0 else _format_paraphrase_question(fact, rng)
        )
        examples.append(
            {
                "prompt": prompt,
                "response": abstention_answer.strip(),
                "relation": fact.relation,
                "source": "synthetic_sft_abstention",
            }
        )
    return bank_facts, examples


def build_starter_chat_sft_examples(
    *, seed: int = 20260501, count: int = 120
) -> list[dict[str, str]]:
    """Build deterministic short conversational and instruction-following SFT items."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []
    rng = random.Random(seed)
    base_pairs: list[tuple[str, str]] = [
        ("Hello!", "Hello! How can I help you today?"),
        ("Hi there.", "Hi! What would you like to check or build?"),
        (
            "Who are you?",
            "I am Orbit-Memory, a compact local assistant with conditional memory lookup.",
        ),
        (
            "What is today's live date?",
            "Unknown — I do not have live clock or internet access.",
        ),
        (
            "Can you browse the live web?",
            "No — I answer from local memory and context without live web access.",
        ),
    ]
    examples: list[dict[str, str]] = []
    for idx in range(count):
        if idx % 3 == 0:
            a = rng.randint(2, 49)
            b = rng.randint(2, 49)
            prompt = f"Compute {a} + {b}."
            response = str(a + b)
        elif idx % 3 == 1:
            city = rng.choice(_CITIES)
            person = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            entity = f"Note-{idx:04d}"
            prompt = f"Context: {person} leads {entity} in {city}. Who leads {entity}?"
            response = person
        else:
            prompt, response = base_pairs[idx % len(base_pairs)]
        examples.append(
            {
                "prompt": prompt,
                "response": response,
                "source": "starter_chat_sft",
            }
        )
    return examples


def load_sft_records(path: Path) -> list[dict[str, str]]:
    """Load validated JSONL SFT records (prompt/response or chat messages)."""
    assert_not_locked_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing SFT JSONL file: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            if "messages" in row:
                msgs = row["messages"]
                if not isinstance(msgs, list) or len(msgs) < 2:
                    raise ValueError(
                        f"Invalid messages list in {path}:{line_no}; need >=2 turns"
                    )
                for m in msgs:
                    if (
                        not isinstance(m, dict)
                        or not isinstance(m.get("role"), str)
                        or not isinstance(m.get("content"), str)
                    ):
                        raise ValueError(
                            f"Every message in {path}:{line_no} requires string 'role' and 'content'"
                        )
                last = msgs[-1]
                if last["role"] != "assistant":
                    raise ValueError(
                        f"Final message must be assistant in {path}:{line_no}"
                    )
                response = last["content"].strip()
                prior = [
                    f"{m['role'].strip().capitalize()}: {m['content'].strip()}"
                    for m in msgs[:-1]
                ]
                if any(
                    not m["content"].strip() or not m["role"].strip() for m in msgs[:-1]
                ):
                    raise ValueError(f"Empty role or content in {path}:{line_no}")
                prompt = "\n".join(prior) + "\nAssistant:" if prior else ""
            elif "prompt" in row and "response" in row:
                prompt = str(row["prompt"]).rstrip()
                response = str(row["response"]).strip()
            else:
                raise ValueError(
                    f"Record in {path}:{line_no} needs ('prompt','response') or 'messages'"
                )
            if not prompt or not response:
                raise ValueError(f"Empty prompt or response in {path}:{line_no}")
            rec: dict[str, str] = {
                "prompt": prompt,
                "response": response,
                "source": str(row.get("source", "jsonl_sft")),
            }
            ctx = row.get("context") or row.get("memory")
            if isinstance(ctx, str) and ctx.strip():
                rec["context"] = ctx.strip()
            records.append(rec)
    if not records:
        raise ValueError(f"No SFT records found in {path}")
    return records


def encode_sft_pair(
    prompt: str,
    response: str,
    encode_fn: Callable[[str], list[int]],
    *,
    max_seq: int,
    pad_id: int = 0,
) -> tuple[list[int], list[int]]:
    """Encode an SFT (prompt, response) pair with -100 masking on prompt & padding."""
    prompt_clean = prompt.rstrip()
    response_clean = response.strip()
    if not prompt_clean or not response_clean:
        raise ValueError("SFT prompt and response must both be non-empty")

    prompt_ids, target_base = encode_probe_pair(
        prompt_clean, response_clean, encode_fn, max_seq=max_seq
    )
    newline_ids = [int(i) for i in encode_fn("\n")]
    target_ids = target_base + newline_ids
    full_ids = prompt_ids + target_ids
    if len(full_ids) - 1 > max_seq:
        raise ValueError(
            f"Encoded SFT sequence length {len(full_ids) - 1} exceeds max_seq={max_seq}"
        )
    xs = full_ids[:-1]
    ys = ([-100] * (len(prompt_ids) - 1)) + target_ids
    if len(xs) != len(ys):
        raise AssertionError("Mismatched xs and ys lengths in encode_sft_pair")
    if len(xs) < max_seq:
        pad_count = max_seq - len(xs)
        xs = xs + [pad_id] * pad_count
        ys = ys + [-100] * pad_count
    return xs, ys


@dataclass(frozen=True)
class ReasoningItem:
    """One synthetic non-probe multi-step reasoning or arithmetic item."""

    item_id: str
    difficulty: str  # "shallow" | "deep"
    task_type: str
    question: str
    expected_answer: str


def _make_reasoning_item(
    *,
    item_id: str,
    difficulty: str,
    task_idx: int,
    rng: random.Random,
    eval_split: bool,
) -> ReasoningItem:
    """Generate a single synthetic reasoning item disjoint from Suite v3 probes."""
    if difficulty == "shallow":
        if task_idx == 0:
            # Simple 1-step arithmetic (addition, subtraction, small multiply).
            op = rng.choice(("+", "-", "*"))
            if op == "+":
                a, b = rng.randint(1, 25), rng.randint(1, 25)
                ans = a + b
                q = rng.choice((f"Compute {a} + {b}.", f"Find the sum of {a} and {b}."))
            elif op == "-":
                b = rng.randint(1, 20)
                a = b + rng.randint(0, 25)
                ans = a - b
                q = rng.choice((f"Compute {a} - {b}.", f"What is {a} minus {b}?"))
            else:
                a, b = rng.randint(2, 9), rng.randint(2, 9)
                ans = a * b
                q = rng.choice((f"Compute {a} * {b}.", f"Calculate {a} times {b}."))
            return ReasoningItem(item_id, difficulty, "arith_1step", q, str(ans))
        if task_idx == 1:
            # 2-step sequential state update.
            start = rng.randint(5, 25)
            d1 = rng.randint(2, 9)
            d2 = rng.randint(1, min(start + d1, 9))
            ans = start + d1 - d2
            subject = "jar" if not eval_split else "basket"
            item_word = "coins" if not eval_split else "marbles"
            q = f"A {subject} has {start} {item_word}. Add {d1}, then remove {d2}. Total:"
            return ReasoningItem(item_id, difficulty, "state_2step", q, str(ans))
        # Short list max or even count (3–4 numbers).
        nums = [rng.randint(1, 30) for _ in range(rng.choice((3, 4)))]
        nums_str = ", ".join(str(v) for v in nums)
        if rng.random() < 0.5:
            ans = max(nums)
            q = f"Which number is largest: {nums_str}?"
            return ReasoningItem(item_id, difficulty, "list_max_short", q, str(ans))
        ans = sum(1 for v in nums if v % 2 == 0)
        q = f"Count the even numbers in: {nums_str}."
        return ReasoningItem(item_id, difficulty, "list_even_short", q, str(ans))

    # Deep multi-step tasks (3–5 sequential operations, carry arithmetic, composition).
    if task_idx == 0:
        n_steps = rng.choice((3, 4, 5))
        cur = rng.randint(12, 48)
        start_val = cur
        ops_text: list[str] = []
        for _ in range(n_steps):
            if cur >= 4 and rng.random() >= 0.55:
                val = rng.randint(3, min(cur, 18))
                cur -= val
                ops_text.append(f"subtract {val}")
            else:
                val = rng.randint(4, 24)
                cur += val
                ops_text.append(f"add {val}")
        chain = ", then ".join(ops_text)
        q = f"Start with {start_val}, {chain}. Result:"
        return ReasoningItem(item_id, difficulty, "arith_chain", q, str(cur))
    if task_idx == 1:
        # Multi-step word-state tracking (4 steps).
        start = rng.randint(10, 35)
        cur = start
        steps_txt: list[str] = []
        up_w, dn_w, noun = (
            ("pack", "ship", "crate") if not eval_split else ("load", "unload", "cart")
        )
        for _ in range(4):
            if cur >= 3 and rng.random() >= 0.55:
                v = rng.randint(2, min(cur, 12))
                cur -= v
                steps_txt.append(f"{dn_w} {v}")
            else:
                v = rng.randint(3, 16)
                cur += v
                steps_txt.append(f"{up_w} {v}")
        q = f"A {noun} starts with {start} units; " + ", ".join(steps_txt) + ". Final:"
        return ReasoningItem(item_id, difficulty, "state_4step", q, str(cur))
    if task_idx == 2:
        # 2-digit carry addition / borrow subtraction or 3-term expression.
        mode = rng.randint(0, 2)
        if mode == 0:
            a, b = rng.randint(15, 95), rng.randint(15, 95)
            q = f"Compute {a} + {b}."
            return ReasoningItem(item_id, difficulty, "arith_carry", q, str(a + b))
        if mode == 1:
            b = rng.randint(14, 79)
            a = b + rng.randint(11, 89)
            q = f"Compute {a} - {b}."
            return ReasoningItem(item_id, difficulty, "arith_borrow", q, str(a - b))
        a, b, c = rng.randint(3, 12), rng.randint(2, 9), rng.randint(1, 25)
        q = f"Evaluate ({a} * {b}) + {c}."
        return ReasoningItem(item_id, difficulty, "arith_nested", q, str(a * b + c))
    # 3-step named-value composition (distinct wording from probes).
    x = rng.randint(5, 30)
    a = rng.randint(2, 18)
    b = rng.randint(1, min(x + a - 1, 14))
    c = rng.randint(2, 15)
    ans = (x + a) - b + c
    names = (
        ("alpha", "beta", "gamma", "delta")
        if not eval_split
        else ("north", "east", "south", "west")
    )
    q = (
        f"If {names[0]} is {x}, {names[1]} is {names[0]} + {a}, "
        f"{names[2]} is {names[1]} - {b}, and {names[3]} is {names[2]} + {c}, "
        f"what is {names[3]}?"
    )
    return ReasoningItem(item_id, difficulty, "word_compose", q, str(ans))


def build_reasoning_examples(
    *,
    seed: int = 20260601,
    count: int = 600,
    deep_fraction: float = 0.5,
) -> list[dict[str, str]]:
    """Build deterministic non-probe SFT reasoning/arithmetic examples."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if not (0.0 <= deep_fraction <= 1.0):
        raise ValueError(f"deep_fraction must be in [0, 1], got {deep_fraction}")
    if count == 0:
        return []
    rng = random.Random(seed)
    n_deep = int(round(count * deep_fraction))
    n_shallow = count - n_deep
    items: list[ReasoningItem] = []
    for idx in range(n_shallow):
        items.append(
            _make_reasoning_item(
                item_id=f"rs_tr_s_{idx:04d}",
                difficulty="shallow",
                task_idx=idx % 3,
                rng=rng,
                eval_split=False,
            )
        )
    for idx in range(n_deep):
        items.append(
            _make_reasoning_item(
                item_id=f"rs_tr_d_{idx:04d}",
                difficulty="deep",
                task_idx=idx % 4,
                rng=rng,
                eval_split=False,
            )
        )
    rng.shuffle(items)
    return [
        {
            "prompt": item.question,
            "response": item.expected_answer,
            "difficulty": item.difficulty,
            "task_type": item.task_type,
            "source": f"synthetic_reasoning_{item.difficulty}",
        }
        for item in items
    ]


def build_reasoning_eval_suite(
    *,
    seed: int = 20260701,
    n_shallow: int = 100,
    n_deep: int = 100,
) -> list[ReasoningItem]:
    """Build a held-out shallow-vs-deep reasoning eval suite (eval-only wording)."""
    if n_shallow < 0 or n_deep < 0:
        raise ValueError("Slice counts must be non-negative")
    if n_shallow + n_deep == 0:
        raise ValueError("Reasoning eval suite requires at least one item")
    rng = random.Random(seed)
    items: list[ReasoningItem] = []
    for idx in range(n_shallow):
        items.append(
            _make_reasoning_item(
                item_id=f"rs_ev_s_{idx:04d}",
                difficulty="shallow",
                task_idx=idx % 3,
                rng=rng,
                eval_split=True,
            )
        )
    for idx in range(n_deep):
        items.append(
            _make_reasoning_item(
                item_id=f"rs_ev_d_{idx:04d}",
                difficulty="deep",
                task_idx=idx % 4,
                rng=rng,
                eval_split=True,
            )
        )
    return items
