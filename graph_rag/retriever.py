"""Keyword, semantic and graph search, merged into one ranking."""
from __future__ import annotations

import math
import re
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from operator import mul
from typing import Any, Callable, Iterable, Iterator, Sequence

from graph_rag.graph import GraphEdge, KnowledgeGraph
from graph_rag.ingest import Chunk, Triple, chunk_document, extract_triples
from graph_rag.text import ngrams, prose, stem

RRF_K = 60
HEADING_WEIGHT = 2  # a word in the page title or section heading counts like two in the text
PAGE_WEIGHT = 1.0  # how much a page that fits the query lifts its passages
_WORD = re.compile(r"(?<![\w./-])[A-Za-z][a-z]+(?![\w/(-]|\.\w)")  # not parts of foo.bar or foo/bar

# Takes texts, returns one vector per text.
Embedder = Callable[[Sequence[str]], Iterable[Sequence[float]]]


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


class _BM25:
    """An Okapi BM25 index that documents can be removed from."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._terms: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._total = 0

    def add(self, key: str, terms: Counter[str]) -> None:
        self._terms[key] = terms
        self._lengths[key] = terms.total()
        self._total += self._lengths[key]
        for term, count in terms.items():
            self._postings[term][key] = count

    def remove(self, key: str) -> None:
        for term in self._terms.pop(key):
            del self._postings[term][key]
        self._total -= self._lengths.pop(key)

    def rarity(self, terms: Sequence[str]) -> float:
        """0 if every entry has all the terms, 1 if one of them is in no more than one entry."""
        size = len(self._lengths)
        fewest = min((len(self._postings.get(term, ())) for term in terms), default=size)
        return math.log((size + 1) / (fewest + 1)) / math.log((size + 1) / 2) if size > 1 else 1.0

    def scores(self, terms: Sequence[str]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        size = len(self._lengths)
        average = self._total / size if size else 1
        for term in terms:
            matching = self._postings.get(term, {})
            idf = math.log(1 + (size - len(matching) + 0.5) / (len(matching) + 0.5))
            for key, count in matching.items():
                norm = self.k1 * (1 - self.b + self.b * self._lengths[key] / average)
                scores[key] += idf * count * (self.k1 + 1) / (count + norm)
        return scores


@dataclass
class _Document:
    chunk_ids: list[str]
    triples: list[Triple]
    lower: Counter[str]
    capitalized: Counter[str]


def _unit(vector: Sequence[float]) -> array[float]:
    length = math.sqrt(sum(map(mul, vector, vector)))
    return array("f", (v / length for v in vector) if length else vector)


class HybridGraphRetriever:
    """Indexes documents in memory and searches them.

    Pass `embed` (a list of texts -> a list of vectors) to add search by meaning.
    """

    def __init__(self, embed: Embedder | None = None, weights: dict[str, float] | None = None) -> None:
        self.embed = embed
        # The graph breaks ties more than it ranks. See benchmarks/.
        self.weights = weights or {"keyword": 1.0, "semantic": 1.0, "graph": 0.1}
        self.chunks: dict[str, Chunk] = {}
        self._documents: dict[str, _Document] = {}
        self._passages = _BM25()
        self._pages = _BM25()
        self._vectors: dict[str, array[float]] = {}
        self._lower: Counter[str] = Counter()
        self._capitalized: Counter[str] = Counter()
        self._graph: KnowledgeGraph | None = None

    @property
    def doc_ids(self) -> list[str]:
        return list(self._documents)

    def passages(self, doc_id: str) -> list[Chunk]:
        """All passages of a document, in order."""
        return [self.chunks[c] for c in self._documents[doc_id].chunk_ids] if doc_id in self._documents else []

    def index_document(self, doc_id: str, text: str) -> list[Chunk]:
        """Adds a document, or replaces the one with the same id."""
        self.remove_document(doc_id)
        chunks = chunk_document(doc_id, text)
        document = _Document([c.chunk_id for c in chunks], [], Counter(), Counter())
        page: Counter[str] = Counter()
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            body = Counter(ngrams(chunk.text))
            headings = Counter(ngrams(chunk.title) + ngrams(chunk.section))
            for term, count in headings.items():
                body[term] += HEADING_WEIGHT * count
            self._passages.add(chunk.chunk_id, body)
            page.update(body)
            document.triples += extract_triples(chunk)
            for word in _WORD.findall(prose(chunk.text)):
                (document.lower if word[0].islower() else document.capitalized)[stem(word.lower())] += 1
        self._pages.add(doc_id, page)
        self._lower.update(document.lower)
        self._capitalized.update(document.capitalized)
        self._documents[doc_id] = document
        self._graph = None
        return chunks

    def remove_document(self, doc_id: str) -> None:
        document = self._documents.pop(doc_id, None)
        if document is None:
            return
        for chunk_id in document.chunk_ids:
            del self.chunks[chunk_id]
            self._passages.remove(chunk_id)
            self._vectors.pop(chunk_id, None)
        self._pages.remove(doc_id)
        self._lower.subtract(document.lower)
        self._capitalized.subtract(document.capitalized)
        self._graph = None

    @property
    def graph(self) -> KnowledgeGraph:
        """Built on first use, because telling names from ordinary words needs the whole corpus."""
        if self._graph is None:
            graph = KnowledgeGraph()
            for document in self._documents.values():
                for triple in document.triples:
                    if not (self._is_ordinary(triple.subject) or self._is_ordinary(triple.obj)):
                        graph.add_triple(triple)
            self._graph = graph
        return self._graph

    def _is_ordinary(self, name: str) -> bool:
        """True for a word like "Request" that the documents mostly write in lower case."""
        word = stem(name.lower())
        return bool(re.fullmatch(r"[A-Z][a-z]+", name)) and self._lower[word] > self._capitalized[word]

    def rarity(self, word: str) -> float:
        """How much a word says about what a text is about: near 0 for one that is everywhere."""
        return min(1.0, self._passages.rarity(ngrams(word)))

    def nearby(self, chunk_id: str) -> list[Chunk]:
        """A passage with the ones right before and after it."""
        ids = self._documents[self.chunks[chunk_id].doc_id].chunk_ids
        at = ids.index(chunk_id)
        return [self.chunks[c] for c in ids[max(0, at - 1) : at + 2]]

    def matching(self, query: str) -> Iterator[Chunk]:
        """Every passage that shares words with the query, best first."""
        return (self.chunks[c] for c in self._rank_keyword(query))

    def _rank_keyword(self, query: str) -> list[str]:
        terms = ngrams(query)
        scores = self._passages.scores(terms)
        pages = self._pages.scores(terms)
        for chunk_id in scores:
            scores[chunk_id] += PAGE_WEIGHT * pages[self.chunks[chunk_id].doc_id]
        return sorted(scores, key=lambda c: (-scores[c], c))

    def embed_passages(self) -> None:
        """Embeds passages that have no vector yet. Search does this itself; call it to do it early."""
        missing = [c for c in self.chunks.values() if c.chunk_id not in self._vectors]
        if self.embed and missing:
            vectors = self.embed([f"{c.title}. {c.section}. {c.text}" for c in missing])
            for chunk, vector in zip(missing, vectors, strict=True):
                self._vectors[chunk.chunk_id] = _unit(vector)

    def _rank_semantic(self, query: str) -> list[str]:
        if not self.embed:
            return []
        self.embed_passages()
        [vector] = self.embed([query])
        vector = _unit(vector)
        scored = [(sum(map(mul, vector, v)), c) for c, v in self._vectors.items()]
        return [c for score, c in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0]

    def search(
        self,
        query: str,
        top_k: int = 5,
        weights: dict[str, float] | None = None,
        per_page: int = 2,
    ) -> list[RetrievalHit]:
        """Ranks passages in each channel, then merges the rankings with Reciprocal Rank Fusion.

        At most `per_page` passages come from the same document, so one long page cannot fill the list.
        """
        if top_k <= 0 or not query.strip():
            return []
        weights = weights or self.weights
        depth = max(top_k * 4, 40)
        walk = self.graph.walk(self.graph.entities_in(query))[:depth]
        rankings = {
            "keyword": self._rank_keyword(query)[:depth],
            "semantic": self._rank_semantic(query)[:depth] if weights.get("semantic") else [],
            "graph": [hit.chunk_id for hit in walk],
        }
        scores: dict[str, float] = defaultdict(float)
        ranks: dict[str, dict[str, int]] = defaultdict(dict)
        for channel, ranking in rankings.items():
            if weights.get(channel, 0) <= 0:
                continue
            for rank, chunk_id in enumerate(ranking, 1):
                scores[chunk_id] += weights[channel] / (RRF_K + rank)
                ranks[chunk_id][channel] = rank

        paths = {hit.chunk_id: hit.path for hit in walk}
        taken: Counter[str] = Counter()
        hits: list[RetrievalHit] = []
        for chunk_id in sorted(scores, key=lambda c: (-scores[c], c)):
            c = self.chunks[chunk_id]
            taken[c.doc_id] += 1
            if taken[c.doc_id] > per_page:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id,
                    c.doc_id,
                    c.section,
                    c.text,
                    scores[chunk_id],
                    c.line,
                    c.title,
                    ranks[chunk_id],
                    paths.get(chunk_id, []),
                )
            )
            if len(hits) == top_k:
                break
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
