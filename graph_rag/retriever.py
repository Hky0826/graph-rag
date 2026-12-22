"""Keyword, vector and graph retrieval, merged into one ranking."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from graph_rag.graph import GraphEdge, KnowledgeGraph
from graph_rag.ingest import Chunk, Triple, chunk_document, extract_triples
from graph_rag.text import prose, stem, tokenize

RRF_K = 60
_WORD = re.compile(r"(?<![\w./-])[A-Za-z][a-z]+(?![\w/(-]|\.\w)")  # not parts of foo.bar or foo/bar


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """A stand-in for a real embedding: hashed words and character trigrams.

    It sees that "configure" and "configuration" look alike. It knows nothing about meaning.
    """
    vec = [0.0] * dim
    features = [(word, 2.0) for word in tokenize(text)]
    lowered = " ".join(text.lower().split())
    features += [(lowered[i : i + 3], 1.0) for i in range(len(lowered) - 2)]
    for feature, weight in features:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += weight if h >> 63 else -weight
    return vec


def _normalize(vec: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(v * v for v in vec))
    return [v / length for v in vec] if length > 1e-12 else list(vec)


@dataclass
class RetrievalHit:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    score: float
    line: int = 1
    title: str = ""
    ranks: dict[str, int] = field(default_factory=dict)  # channel -> position in that ranking
    path: list[GraphEdge] = field(default_factory=list)  # how the graph got here from the query


class HybridGraphRetriever:
    """Indexes documents in memory and searches them.

    Pass `embed` (text -> vector) to use a real embedding model for the vector channel.
    """

    def __init__(
        self,
        embed: Callable[[str], Sequence[float]] | None = None,
        weights: dict[str, float] | None = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.k1, self.b = k1, b
        self.embed = embed or hash_embed
        # Below this, two hashed vectors are only alike by accident.
        self.min_similarity = 0.0 if embed else 0.25
        # The hashed vectors and the graph break ties more than they rank. See benchmarks/.
        self.weights = weights or {"keyword": 1.0, "vector": 1.0 if embed else 0.3, "graph": 0.1}
        self.chunks: dict[str, Chunk] = {}
        self.doc_ids: set[str] = set()
        self._vectors: dict[str, list[float]] = {}
        self._counts: dict[str, Counter[str]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._triples: list[Triple] = []
        self._lower: Counter[str] = Counter()
        self._capitalized: Counter[str] = Counter()
        self._graph: KnowledgeGraph | None = None

    def index_document(self, doc_id: str, text: str) -> list[Chunk]:
        if doc_id in self.doc_ids:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self.doc_ids.add(doc_id)
        chunks = chunk_document(doc_id, text)
        for chunk in chunks:
            # Headings are searchable too: questions tend to use their words.
            searchable = f"{chunk.title} {chunk.section} {chunk.text}"
            self.chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = _normalize(self.embed(searchable))
            self._counts[chunk.chunk_id] = Counter(tokenize(searchable))
            for token in self._counts[chunk.chunk_id]:
                self._postings[token].add(chunk.chunk_id)
            self._triples += extract_triples(chunk)
            for word in _WORD.findall(prose(chunk.text)):
                (self._lower if word[0].islower() else self._capitalized)[stem(word.lower())] += 1
        self._graph = None
        return chunks

    @property
    def graph(self) -> KnowledgeGraph:
        """Built on first use, because telling names from ordinary words needs the whole corpus."""
        if self._graph is None:
            self._graph = KnowledgeGraph()
            for triple in self._triples:
                if not (self._is_ordinary(triple.subject) or self._is_ordinary(triple.obj)):
                    self._graph.add_triple(triple)
        return self._graph

    def _is_ordinary(self, name: str) -> bool:
        """True for a word like "Request" that the documents mostly write in lower case."""
        word = stem(name.lower())
        return bool(re.fullmatch(r"[A-Z][a-z]+", name)) and self._lower[word] > self._capitalized[word]

    def _rank_vector(self, query: str) -> list[str]:
        vector = _normalize(self.embed(query))
        scored = [(sum(x * y for x, y in zip(vector, v)), cid) for cid, v in self._vectors.items()]
        return [cid for score, cid in sorted(scored, key=lambda x: (-x[0], x[1])) if score > self.min_similarity]

    def _rank_keyword(self, query: str) -> list[str]:
        """Okapi BM25."""
        lengths = {cid: counts.total() for cid, counts in self._counts.items()}
        average = sum(lengths.values()) / max(1, len(lengths))
        scores: dict[str, float] = defaultdict(float)
        for token in tokenize(query):
            matching = self._postings.get(token, set())
            idf = math.log(1 + (len(self.chunks) - len(matching) + 0.5) / (len(matching) + 0.5))
            for cid in matching:
                tf = self._counts[cid][token]
                norm = self.k1 * (1 - self.b + self.b * lengths[cid] / average)
                scores[cid] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores, key=lambda cid: (-scores[cid], cid))

    def search(
        self, query: str, top_k: int = 5, max_hops: int = 2, weights: dict[str, float] | None = None
    ) -> list[RetrievalHit]:
        """Ranks chunks in each channel, then merges the rankings with Reciprocal Rank Fusion."""
        if top_k <= 0 or not query.strip():
            return []
        weights = weights or self.weights
        depth = max(top_k * 3, 20)
        walk = self.graph.walk(self.graph.entities_in(query), max_hops=max_hops)[:depth]
        rankings = {
            "keyword": self._rank_keyword(query)[:depth],
            "vector": self._rank_vector(query)[:depth],
            "graph": [hit.chunk_id for hit in walk],
        }
        scores: dict[str, float] = defaultdict(float)
        ranks: dict[str, dict[str, int]] = defaultdict(dict)
        for channel, ranking in rankings.items():
            if weights.get(channel, 0) <= 0:
                continue
            for rank, cid in enumerate(ranking, 1):
                scores[cid] += weights[channel] / (RRF_K + rank)
                ranks[cid][channel] = rank

        paths = {hit.chunk_id: hit.path for hit in walk}
        hits = []
        for cid in sorted(scores, key=lambda c: (-scores[c], c))[:top_k]:
            c = self.chunks[cid]
            hits.append(
                RetrievalHit(
                    cid, c.doc_id, c.section, c.text, scores[cid], c.line, c.title, ranks[cid], paths.get(cid, [])
                )
            )
        return hits

    def connections(self, query: str, limit: int = 3) -> list[list[GraphEdge]]:
        """Chains of relations that link the entities named in the query to each other."""
        named = self.graph.entities_in(query)
        pairs = [(a, b) for i, a in enumerate(named) for b in named[i + 1 :]]
        paths = [path for a, b in pairs if (path := self.graph.find_path(a, b))]
        return sorted(paths, key=len)[:limit]

    def describe(self, edge: GraphEdge) -> dict[str, Any]:
        """An edge with readable names and the places that support it."""
        sources = sorted((self.chunks[c].doc_id, self.chunks[c].line) for c in edge.chunk_ids)
        return {
            "source": self.graph.label(edge.source),
            "relation": edge.relation,
            "target": self.graph.label(edge.target),
            "stated": edge.stated,
            "where": [f"{doc}:{line}" for doc, line in sources],
        }
