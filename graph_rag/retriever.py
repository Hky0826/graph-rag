from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from graph_rag.graph import KnowledgeGraph
from graph_rag.ingest import Chunk, chunk_document, extract_triples


def _tokenize(text: str) -> list[str]:
    stop = {"a", "an", "the", "and", "or", "of", "to", "in", "is", "it", "for", "on", "with", "as", "by"}
    return [
        t for t in re.findall(r"[a-z0-9_-]+", text.lower())
        if len(t) > 1 and t not in stop
    ]


def _hash_embed(text: str, dim: int = 128) -> list[float]:
    vec = [0.0] * dim
    norm = text.lower().strip()
    for tok in _tokenize(norm):
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 2.0 if ((h >> 63) & 1) == 0 else -2.0
    for i in range(max(0, len(norm) - 2)):
        tri = norm[i : i + 3]
        h = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 1.0 if ((h >> 63) & 1) == 0 else -1.0
    mag = math.sqrt(sum(v * v for v in vec))
    return [v / mag for v in vec] if mag > 1e-12 else vec


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class RetrievalHit:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    rrf_score: float
    channels: list[str] = field(default_factory=list)
    graph_path: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "section": self.section,
            "text": self.text,
            "rrf_score": round(self.rrf_score, 5),
            "channels": self.channels,
            "graph_path": self.graph_path,
        }


class HybridGraphRetriever:
    """3-way Hybrid RAG Engine: Dense Vector + Okapi BM25 + Multi-Hop Knowledge Graph fused via RRF."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: dict[str, Chunk] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.doc_tokens: dict[str, Counter[str]] = {}
        self.doc_lens: dict[str, int] = {}
        self.postings: dict[str, set[str]] = defaultdict(set)
        self.graph = KnowledgeGraph()

    def index_document(self, doc_id: str, text: str) -> list[Chunk]:
        chunks = chunk_document(doc_id, text)
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            self.embeddings[chunk.chunk_id] = _hash_embed(chunk.text)
            toks = _tokenize(chunk.text)
            self.doc_tokens[chunk.chunk_id] = Counter(toks)
            self.doc_lens[chunk.chunk_id] = len(toks)
            for t in set(toks):
                self.postings[t].add(chunk.chunk_id)

            for triple in extract_triples(chunk):
                self.graph.add_triple(triple)
        return chunks

    def _search_dense(self, query: str, k: int) -> list[tuple[str, float]]:
        qv = _hash_embed(query)
        scored = [(cid, _cosine(qv, vec)) for cid, vec in self.embeddings.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def _search_bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []
        avg_dl = max(1.0, sum(self.doc_lens.values()) / n_docs)
        scores: dict[str, float] = defaultdict(float)
        for term in _tokenize(query):
            cids = self.postings.get(term)
            if not cids:
                continue
            df = len(cids)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for cid in cids:
                tf = self.doc_tokens[cid][term]
                dl = self.doc_lens[cid]
                norm = self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[cid] += idf * ((tf * (self.k1 + 1.0)) / (tf + norm))
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        max_hops: int = 2,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.3),
    ) -> list[RetrievalHit]:
        """Fuses Dense, BM25, and Multi-Hop Graph rankings using Reciprocal Rank Fusion (k=60)."""
        fetch_k = max(top_k * 3, 12)
        dense_hits = self._search_dense(query, fetch_k)
        bm25_hits = self._search_bm25(query, fetch_k)
        seeds = self.graph.match_seed_entities(query)
        graph_hits = self.graph.traverse_multi_hop(seeds, max_hops=max_hops)[:fetch_k]

        w_dense, w_bm25, w_graph = weights
        k_rrf = 60.0
        table: dict[str, dict[str, Any]] = {}

        def add_rank(cid: str, rank: int, w: float, channel: str, path: list[str] | None = None) -> None:
            entry = table.setdefault(cid, {"score": 0.0, "channels": [], "path": []})
            entry["score"] += w / (k_rrf + rank)
            if channel not in entry["channels"]:
                entry["channels"].append(channel)
            if path and len(path) > len(entry["path"]):
                entry["path"] = path

        for idx, (cid, sc) in enumerate(dense_hits, 1):
            if sc > 0.05:
                add_rank(cid, idx, w_dense, "dense")
        for idx, (cid, sc) in enumerate(bm25_hits, 1):
            if sc > 0.0:
                add_rank(cid, idx, w_bm25, "bm25")
        for idx, ghit in enumerate(graph_hits, 1):
            add_rank(ghit.chunk_id, idx, w_graph, "graph", ghit.path)

        results: list[RetrievalHit] = []
        for cid, info in table.items():
            ch = self.chunks[cid]
            results.append(
                RetrievalHit(
                    chunk_id=cid,
                    doc_id=ch.doc_id,
                    section=ch.section,
                    text=ch.text,
                    rrf_score=info["score"],
                    channels=info["channels"],
                    graph_path=info["path"],
                )
            )
        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]
