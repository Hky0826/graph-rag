from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from graph_rag.graph import KnowledgeGraph
from graph_rag.ingest import Chunk, chunk_document, extract_triples


_STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how in is it its of on or that the these this
    those to was what when where which who why will with""".split()
)


def _tokenize(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())
        if len(t) > 1 and t not in _STOPWORDS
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


def _normalize(vec: Sequence[float]) -> list[float]:
    mag = math.sqrt(sum(v * v for v in vec))
    return [v / mag for v in vec] if mag > 1e-12 else list(vec)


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
    """3-way hybrid retriever: vector similarity + Okapi BM25 + knowledge graph, fused with RRF.

    The default vector channel is a hashed word and character-trigram vector. It matches similar
    spelling, not meaning. Pass `embed` (text -> list of floats) to use a semantic model.
    """

    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        embed: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        self.embed = embed or _hash_embed
        self.doc_ids: set[str] = set()
        self.k1 = k1
        self.b = b
        self.chunks: dict[str, Chunk] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.doc_tokens: dict[str, Counter[str]] = {}
        self.doc_lens: dict[str, int] = {}
        self.postings: dict[str, set[str]] = defaultdict(set)
        self.graph = KnowledgeGraph()

    def index_document(self, doc_id: str, text: str) -> list[Chunk]:
        if doc_id in self.doc_ids:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self.doc_ids.add(doc_id)
        chunks = chunk_document(doc_id, text)
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            self.embeddings[chunk.chunk_id] = _normalize(self.embed(f"{chunk.section}. {chunk.text}"))
            # The section title is indexed too, since questions often use its words.
            toks = _tokenize(chunk.text if chunk.section == "root" else f"{chunk.section} {chunk.text}")
            self.doc_tokens[chunk.chunk_id] = Counter(toks)
            self.doc_lens[chunk.chunk_id] = len(toks)
            for t in set(toks):
                self.postings[t].add(chunk.chunk_id)

            for triple in extract_triples(chunk):
                self.graph.add_triple(triple)
        return chunks

    def _search_dense(self, query: str, k: int) -> list[tuple[str, float]]:
        qv = _normalize(self.embed(query))
        scored = [(cid, _cosine(qv, vec)) for cid, vec in self.embeddings.items()]
        scored.sort(key=lambda x: (-x[1], x[0]))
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
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    def connections(self, query: str, max_paths: int = 3) -> list[list[str]]:
        """Graph paths that link the entities named in the query to each other."""
        seeds = self.graph.match_seed_entities(query)
        paths = [
            path
            for i, a in enumerate(seeds)
            for b in seeds[i + 1 :]
            if (path := self.graph.find_path(a, b))
        ]
        return paths[:max_paths]

    def search(
        self,
        query: str,
        top_k: int = 5,
        max_hops: int = 2,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.3),
    ) -> list[RetrievalHit]:
        """Fuses Dense, BM25, and Multi-Hop Graph rankings using Reciprocal Rank Fusion (k=60)."""
        if top_k <= 0 or not query.strip():
            return []
        fetch_k = max(top_k * 3, 12)
        dense_hits = self._search_dense(query, fetch_k)
        bm25_hits = self._search_bm25(query, fetch_k)
        seeds = self.graph.match_seed_entities(query)
        graph_hits = self.graph.traverse_multi_hop(seeds, max_hops=max_hops)[:fetch_k]

        w_dense, w_bm25, w_graph = weights
        k_rrf = 60.0
        table: dict[str, dict[str, Any]] = {}

        def add_rank(cid: str, rank: int, w: float, channel: str, path: list[str] | None = None) -> None:
            if w <= 0:
                return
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
        results.sort(key=lambda r: (-r.rrf_score, r.chunk_id))
        return results[:top_k]
