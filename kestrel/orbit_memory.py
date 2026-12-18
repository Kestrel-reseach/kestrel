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
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kestrel.knowledge_store import Chunk, HashVectorizer, KnowledgeStore
from kestrel.orbit_core import OrbitConfig, b1_plain_layers, block_params
from kestrel.orbit_probes import assert_not_locked_path

VARIANTS = ("O2", "B1_retrieval", "Orbit_Memory")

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
        rel_idx = len(facts) % 3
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
        facts.append(
            SyntheticFact(
                fact_id=f"fact_{len(facts):04d}",
                split=split,
                relation=relation,
                entity=entity,
                fact_text=fact_text,
                question=question,
                answer=answer,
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


def _tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving hyphenated entity IDs."""
    return _BM25_TOK.findall(text.lower())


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

    def lookup(self, queries: list[str]) -> list[tuple[Chunk, list[int]]]:
        """Retrieve the top-1 BM25 (Chunk, padded token IDs) pair per query."""
        if not queries:
            return []
        results: list[tuple[Chunk, list[int]]] = []
        for query in queries:
            scores: dict[int, float] = {}
            for term in set(_tokenize_bm25(query)):
                for doc_idx, weight in self._postings.get(term, ()):
                    scores[doc_idx] = scores.get(doc_idx, 0.0) + weight
            best_idx = (
                max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0] if scores else 0
            )
            results.append((self.chunks[best_idx], self.padded_token_ids[best_idx]))
        return results

    def lookup_token_ids(self, queries: list[str]) -> list[list[int]]:
        """Retrieve the top-1 BM25 chunk's padded token IDs for each query string."""
        return [token_ids for _, token_ids in self.lookup(queries)]


def memory_adapter_params(cfg: OrbitConfig, *, max_mem_len: int = 64) -> int:
    """Count parameters of one shared MemoryCrossAttn adapter."""
    # q, k, v, o projections (bias=True) + 2 LayerNorms + mem_pos
    return (
        4 * (cfg.d_model * cfg.d_model + cfg.d_model)
        + 4 * cfg.d_model
        + max_mem_len * cfg.d_model
    )


def variant_memory_accounting(cfg: OrbitConfig, variant: str) -> dict[str, Any]:
    """Compute exact unique params and nominal block FLOPs per token for Phase 2 arms."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Phase 2 variant {variant!r}; expected {VARIANTS}")
    embed = cfg.vocab * cfg.d_model + cfg.max_seq * cfg.d_model
    per_block = block_params(cfg)
    if variant == "O2":
        n_other = cfg.n_layers_total - cfg.loop_count
        uniq_blocks = max(1, n_other // 2) + max(0, n_other - max(1, n_other // 2)) + 1
        mem_params = 0
        max_exec = cfg.n_layers_total
    elif variant == "B1_retrieval":
        uniq_blocks = b1_plain_layers(cfg)
        mem_params = memory_adapter_params(cfg)
        max_exec = uniq_blocks
    else:  # Orbit_Memory
        n_other = cfg.n_layers_total - cfg.loop_count
        uniq_blocks = max(1, n_other // 2) + max(0, n_other - max(1, n_other // 2)) + 1
        # MemoryCrossAttn + mem_gate + halt_gate linear heads
        mem_params = memory_adapter_params(cfg) + 2 * (cfg.d_model + 1)
        max_exec = cfg.n_layers_total

    unique_params = embed + uniq_blocks * per_block + mem_params
    nominal_flops_per_token = 2 * (max_exec * per_block + mem_params)
    return {
        "variant": variant,
        "unique_params": unique_params,
        "unique_blocks": uniq_blocks,
        "max_executed_blocks": max_exec,
        "memory_adapter_params": mem_params,
        "nominal_flops_per_token": nominal_flops_per_token,
    }


def build_orbit_memory_model(
    cfg: OrbitConfig,
    variant: str,
    *,
    halt_threshold: float = 0.90,
    mem_threshold: float = 0.50,
    use_checkpoint: bool = False,
) -> Any:
    """Construct one of the 3 Phase 2 models (O2, B1_retrieval, Orbit_Memory)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Phase 2 variant {variant!r}; expected {VARIANTS}")

    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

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

    class MemoryCrossAttn(nn.Module):
        """Token-causal cross-attention over retrieved memory token embeddings."""

        def __init__(self, max_mem_len: int = 64) -> None:
            super().__init__()
            self.ln_q = nn.LayerNorm(cfg.d_model)
            self.ln_m = nn.LayerNorm(cfg.d_model)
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
            self.halt_threshold = halt_threshold
            self.mem_threshold = mem_threshold
            self.use_checkpoint = use_checkpoint
            self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
            self.pos = nn.Embedding(cfg.max_seq, cfg.d_model)
            nn.init.normal_(self.embed.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)

            if variant == "B1_retrieval":
                n_plain = b1_plain_layers(cfg)
                self.blocks = nn.ModuleList(
                    CausalSelfAttnBlock() for _ in range(n_plain)
                )
                self.mem_attn = MemoryCrossAttn()
            else:
                n_other = cfg.n_layers_total - cfg.loop_count
                n_pre = max(1, n_other // 2)
                n_coda = max(0, n_other - n_pre)
                self.prelude = nn.ModuleList(
                    CausalSelfAttnBlock() for _ in range(n_pre)
                )
                self.core = CausalSelfAttnBlock()
                self.coda = nn.ModuleList(CausalSelfAttnBlock() for _ in range(n_coda))
                if variant == "Orbit_Memory":
                    self.mem_attn = MemoryCrossAttn()
                    self.mem_gate = nn.Linear(cfg.d_model, 1)
                    self.halt_gate = nn.Linear(cfg.d_model, 1)
                    # Initialize gates neutrally (moderate memory use, full loop start).
                    nn.init.zeros_(self.mem_gate.weight)
                    nn.init.constant_(self.mem_gate.bias, 0.0)
                    nn.init.zeros_(self.halt_gate.weight)
                    nn.init.constant_(self.halt_gate.bias, -1.0)

            self.ln_f = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
            self.head.weight = self.embed.weight

        def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                return grad_checkpoint(block, x, use_reentrant=False)
            return block(x)

        def forward(
            self,
            idx: torch.Tensor,
            mem_idx: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, Any]]:
            pos_ids = torch.arange(idx.shape[1], device=idx.device)
            x = self.embed(idx) + self.pos(pos_ids)[None, :, :]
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
                stats["eval_executed_loops"] = float(loops)
                stats["eval_mem_rate"] = 0.0
                return logits, stats

            # Orbit_Memory: conditional memory gate + ACT early-exit inside core.
            if mem_idx is None:
                raise ValueError("Orbit_Memory requires mem_idx")
            mem_emb = self.embed(mem_idx)
            batch_sz, seq_len, _ = x.shape

            if self.training:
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
                cur = x
                for step in range(cfg.loop_count):
                    still_running = remainders > 1e-6
                    run_f = still_running.to(torch.float32)
                    cur = self._run_block(self.core, cur + injected.to(cur.dtype))
                    g_mem = torch.sigmoid(self.mem_gate(cur).float())
                    cur = cur + g_mem.to(cur.dtype) * self.mem_attn(cur, mem_emb)
                    p_halt = torch.sigmoid(self.halt_gate(cur).float())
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
                    expected_loops = expected_loops + float(step + 1) * w
                    active_steps = active_steps + run_f
                    mem_gate_sum = mem_gate_sum + g_mem * run_f
                x = out_acc.to(x.dtype)
                mean_loops = expected_loops.mean()
                mean_mem_gate = (mem_gate_sum / active_steps.clamp_min(1.0)).mean()
                stats["mean_loops"] = mean_loops
                stats["mean_mem_gate"] = mean_mem_gate
                stats["loop_reg"] = mean_loops / float(cfg.loop_count)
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
                    p_halt = torch.sigmoid(self.halt_gate(cur).float())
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
                stats["eval_executed_loops"] = mean_exec
                stats["eval_mem_rate"] = mem_rate

            for block in self.coda:
                x = self._run_block(block, x)
            logits = self.head(self.ln_f(x))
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
) -> float:
    """Estimate actual inference FLOPs/token from executed loops and memory read rate."""
    if variant == "B1_retrieval":
        n_blocks = float(b1_plain_layers(cfg))
        mem_flops = 2.0 * memory_adapter_params(cfg)
    elif variant == "O2":
        n_other = cfg.n_layers_total - cfg.loop_count
        n_blocks = float(n_other) + executed_loops
        mem_flops = 0.0
    else:
        n_other = cfg.n_layers_total - cfg.loop_count
        n_blocks = float(n_other) + executed_loops
        mem_flops = 2.0 * memory_adapter_params(cfg) * (executed_loops * mem_rate)
    return round(2.0 * float(block_params(cfg)) * n_blocks + mem_flops, 2)


def math_is_finite(val: float) -> bool:
    """Check scalar loss finiteness cleanly."""
    return math.isfinite(val)
