"""The graph of names found in the documents, and the walks over it."""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

from graph_rag.ingest import CO_OCCURS, Triple
from graph_rag.text import words

STATED, CO_OCCURRENCE = 1.5, 0.5  # edge weight added by each statement or shared paragraph


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str
    weight: float = 0.0
    chunk_ids: set[str] = field(default_factory=set)

    @property
    def stated(self) -> bool:
        return self.relation != CO_OCCURS

    def starting_at(self, node: str) -> GraphEdge:
        """The edge as seen from `node`. Only co-occurrence reads the same both ways."""
        if self.stated or self.source == node:
            return self
        return replace(self, source=self.target, target=self.source)


@dataclass
class GraphHit:
    chunk_id: str
    score: float
    path: list[GraphEdge]


class KnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}  # id -> {"label": str, "chunks": set[str]}
        self.edges: dict[tuple[str, str, str], GraphEdge] = {}
        self._touching: dict[str, list[GraphEdge]] = defaultdict(list)

    @staticmethod
    def canonical(name: str) -> str:
        return " ".join(words(name))

    def add_entity(self, name: str, chunk_id: str) -> str:
        node = self.canonical(name)
        self.nodes.setdefault(node, {"label": name, "chunks": set()})["chunks"].add(chunk_id)
        return node

    def add_triple(self, triple: Triple) -> None:
        source = self.add_entity(triple.subject, triple.chunk_id)
        target = self.add_entity(triple.obj, triple.chunk_id)
        if source == target:
            return
        if triple.relation == CO_OCCURS:
            source, target = sorted((source, target))
        key = (source, triple.relation, target)
        edge = self.edges.get(key)
        if edge is None:
            edge = self.edges[key] = GraphEdge(source, target, triple.relation)
            self._touching[source].append(edge)
            self._touching[target].append(edge)
        edge.weight += CO_OCCURRENCE if triple.relation == CO_OCCURS else STATED
        edge.chunk_ids.add(triple.chunk_id)

    def label(self, node: str) -> str:
        return self.nodes[node]["label"]

    def neighbors(self, node: str) -> list[tuple[str, GraphEdge]]:
        """Adjacent entities with the edge that links them, strongest first."""
        edges = sorted(self._touching.get(node, []), key=lambda e: (not e.stated, -e.weight))
        return [(e.target if e.source == node else e.source, e) for e in edges]

    def entities_in(self, query: str, limit: int = 6) -> list[str]:
        """Entities named in the query, longest name first. Matches whole words only."""
        text = f" {' '.join(words(query))} "
        found = [node for node in self.nodes if f" {node} " in text]
        # "Bad Request" in the query should not also match an entity called "Request".
        found = [n for n in found if not any(n != m and f" {n} " in f" {m} " for m in found)]
        return sorted(found, key=lambda n: (-len(n), n))[:limit]

    def find_path(self, source: str, target: str, max_hops: int = 4) -> list[GraphEdge]:
        """Shortest chain of edges between two entities. Prefers stated relations throughout."""
        source, target = self.canonical(source), self.canonical(target)
        if source not in self.nodes or target not in self.nodes or source == target:
            return []
        for stated_only in (True, False):
            queue: deque[tuple[str, list[GraphEdge]]] = deque([(source, [])])
            visited = {source}
            while queue:
                current, path = queue.popleft()
                if len(path) >= max_hops:
                    continue
                for other, edge in self.neighbors(current):
                    if other in visited or (stated_only and not edge.stated):
                        continue
                    step = path + [edge.starting_at(current)]
                    if other == target:
                        return step
                    visited.add(other)
                    queue.append((other, step))
        return []

    def walk(self, seeds: Iterable[str], max_hops: int = 2, decay: float = 0.65) -> list[GraphHit]:
        """Ranks chunks by the entities they mention, spreading out from the seed entities.

        A seed starts at 1. Each hop multiplies by `decay` and by the strength of the edge, so a
        stated relation carries three times as far as sharing a paragraph once. A chunk adds up its
        entities, and rare entities count for more than ones that are mentioned everywhere.
        """
        reached: dict[str, tuple[float, list[GraphEdge]]] = {}
        queue: deque[tuple[str, float, list[GraphEdge]]] = deque()
        for seed in seeds:
            if seed in self.nodes:
                reached[seed] = (1.0, [])
                queue.append((seed, 1.0, []))
        while queue:
            node, strength, path = queue.popleft()
            if len(path) >= max_hops or strength < reached[node][0]:
                continue
            for other, edge in self.neighbors(node):
                step = strength * decay * min(1.0, edge.weight / STATED)
                if step > reached.get(other, (0.0, []))[0]:
                    reached[other] = (step, path + [edge])
                    queue.append((other, step, path + [edge]))

        total = len({c for info in self.nodes.values() for c in info["chunks"]})
        scores: dict[str, float] = defaultdict(float)
        best: dict[str, tuple[float, list[GraphEdge]]] = {}
        for node, (strength, path) in reached.items():
            chunk_ids = self.nodes[node]["chunks"]
            value = strength * math.log(1 + total / len(chunk_ids))
            for chunk_id in chunk_ids:
                scores[chunk_id] += value
                if value > best.get(chunk_id, (0.0, []))[0]:
                    best[chunk_id] = (value, path)
        hits = [GraphHit(chunk_id, score, best[chunk_id][1]) for chunk_id, score in scores.items()]
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))

    def neighborhood(
        self, focus: Iterable[str], limit: int = 14, path: Sequence[GraphEdge] = ()
    ) -> dict[str, Any]:
        """A small, drawable subgraph around the focus entities. Edges on `path` are always kept.

        Keeps every stated relation, and only as many co-occurrence links as it takes to hold the
        picture together. Drawing all of them turns any real corpus into a hairball.
        """
        focus = [n for n in dict.fromkeys(focus) if n in self.nodes]
        keep = focus[:limit]
        rings = [[other for other, _ in self.neighbors(node)] for node in keep]
        for position in range(max(map(len, rings), default=0)):
            for ring in rings:
                if position < len(ring) and ring[position] not in keep and len(keep) < limit:
                    keep.append(ring[position])

        chosen, group = set(keep), {n: n for n in keep}

        def root(node: str) -> str:
            while group[node] != node:
                node = group[node]
            return node

        drawn: dict[frozenset[str], GraphEdge] = {}
        ranked = sorted(
            self.edges.values(),
            key=lambda e: (not e.stated, not {e.source, e.target} & set(focus), -e.weight, e.source, e.target),
        )
        for edge in [*path, *ranked]:
            if edge.source in chosen and edge.target in chosen:
                a, b, pair = root(edge.source), root(edge.target), frozenset((edge.source, edge.target))
                if a != b or (edge.stated and pair not in drawn):
                    drawn[pair] = edge
                    group[a] = b
        return {
            "focus": focus,
            "nodes": [{"id": n, "label": self.label(n)} for n in keep],
            "edges": [
                {"source": e.source, "target": e.target, "relation": e.relation, "stated": e.stated}
                for e in drawn.values()
            ],
        }

    def communities(self, iterations: int = 20) -> list[list[str]]:
        """Clusters of entities by label propagation, largest first. Members are most linked first."""
        labels = {node: node for node in self.nodes}
        for _ in range(iterations):
            changed = False
            for node in sorted(self.nodes):
                votes: Counter[str] = Counter()
                for other, edge in self.neighbors(node):
                    votes[labels[other]] += edge.weight
                if votes:
                    winner = min(votes, key=lambda label: (-votes[label], label))
                    if winner != labels[node]:
                        labels[node] = winner
                        changed = True
            if not changed:
                break
        groups: dict[str, list[str]] = defaultdict(list)
        for node, label in labels.items():
            groups[label].append(node)
        for members in groups.values():
            members.sort(key=lambda n: (-len(self._touching.get(n, [])), n))
        return sorted(groups.values(), key=lambda members: (-len(members), members[0]))
