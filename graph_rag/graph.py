from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from graph_rag.ingest import Triple


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str
    weight: float = 1.0
    chunk_ids: set[str] = field(default_factory=set)


@dataclass
class GraphTraversalHit:
    chunk_id: str
    score: float
    path: list[str]


class KnowledgeGraph:
    """Directed multi-relation Knowledge Graph with community detection and multi-hop traversal."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}  # canonical_id -> {"label": str, "chunks": set[str]}
        self.adj: dict[str, list[GraphEdge]] = defaultdict(list)
        self.rev_adj: dict[str, list[GraphEdge]] = defaultdict(list)
        self.edge_index: dict[tuple[str, str, str], GraphEdge] = {}

    @staticmethod
    def canonical(name: str) -> str:
        return " ".join(name.strip().lower().split())

    def add_entity(self, name: str, chunk_id: str | None = None) -> str:
        cid = self.canonical(name)
        if cid not in self.nodes:
            self.nodes[cid] = {"label": name.strip(), "chunks": set()}
        if chunk_id:
            self.nodes[cid]["chunks"].add(chunk_id)
        return cid

    def add_triple(self, triple: Triple) -> None:
        s = self.add_entity(triple.subject, triple.chunk_id)
        o = self.add_entity(triple.obj, triple.chunk_id)
        weight = 0.5 if triple.relation == "CO_OCCURS" else 1.5
        key = (s, triple.relation, o)
        if key in self.edge_index:
            edge = self.edge_index[key]
            edge.weight += weight
            edge.chunk_ids.add(triple.chunk_id)
        else:
            edge = GraphEdge(
                source=s,
                target=o,
                relation=triple.relation,
                weight=weight,
                chunk_ids={triple.chunk_id},
            )
            self.edge_index[key] = edge
            self.adj[s].append(edge)
            self.rev_adj[o].append(edge)

    def match_seed_entities(self, query: str, limit: int = 6) -> list[str]:
        """Finds graph entities named in the query. Matches whole words only."""
        q_tokens = _words(query)
        q_text = f" {' '.join(q_tokens)} "
        q_set = set(q_tokens)
        exact: list[tuple[int, str]] = []
        partial: list[tuple[float, str]] = []
        for cid in self.nodes:
            tokens = _words(cid)
            if not tokens:
                continue
            if f" {' '.join(tokens)} " in q_text:
                exact.append((len(cid), cid))
                continue
            overlap = len(q_set & set(tokens)) / len(set(tokens))
            if overlap >= 0.5:
                partial.append((overlap, cid))
        exact.sort(key=lambda x: (-x[0], x[1]))
        partial.sort(key=lambda x: (-x[0], x[1]))
        # Partial matches are only a fallback for queries that name no entity exactly.
        return [cid for _, cid in (exact or partial)[:limit]]

    def _neighbors(self, node: str) -> list[tuple[str, GraphEdge, bool]]:
        out = [(e.target, e, True) for e in self.adj.get(node, [])]
        return out + [(e.source, e, False) for e in self.rev_adj.get(node, [])]

    @staticmethod
    def _arrow(edge: GraphEdge, forward: bool) -> str:
        tag = edge.relation.split(":")[-1]
        return f"--[{tag}]-->" if forward else f"<--[{tag}]--"

    def find_path(self, source: str, target: str, max_hops: int = 4) -> list[str]:
        """Shortest path between two entities, preferring typed relations over co-occurrence."""
        src, dst = self.canonical(source), self.canonical(target)
        if src not in self.nodes or dst not in self.nodes or src == dst:
            return []
        for typed_only in (True, False):
            queue: deque[tuple[str, int, list[str]]] = deque([(src, 0, [self.nodes[src]["label"]])])
            visited = {src}
            while queue:
                curr, depth, path = queue.popleft()
                if depth >= max_hops:
                    continue
                for nxt, edge, forward in self._neighbors(curr):
                    if nxt in visited or (typed_only and edge.relation == "CO_OCCURS"):
                        continue
                    new_path = path + [self._arrow(edge, forward), self.nodes[nxt]["label"]]
                    if nxt == dst:
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, depth + 1, new_path))
        return []

    def traverse_multi_hop(
        self, seed_entities: list[str], max_hops: int = 2, decay: float = 0.65
    ) -> list[GraphTraversalHit]:
        """Spreads relevance from the seed entities along edges, decaying with each hop.

        An entity's score is the sum over seeds of its best path strength, so an entity linked to
        several query entities ranks above one linked to a single entity. A chunk scores the sum
        of the edges and entities it supports, damped so that long chunks do not win by size.
        """
        entity_scores: dict[str, float] = defaultdict(float)
        chunk_scores: dict[str, dict[str, tuple[float, list[str]]]] = defaultdict(dict)

        def credit(chunk_id: str, key: str, score: float, path: list[str]) -> None:
            if score > chunk_scores[chunk_id].get(key, (0.0, []))[0]:
                chunk_scores[chunk_id][key] = (score, path)

        for seed in seed_entities:
            if seed not in self.nodes:
                continue
            best: dict[str, float] = {seed: 1.0}
            queue: deque[tuple[str, int, list[str]]] = deque([(seed, 0, [self.nodes[seed]["label"]])])
            for chunk_id in self.nodes[seed]["chunks"]:
                credit(chunk_id, seed, 1.0, [self.nodes[seed]["label"]])
            while queue:
                curr, depth, path = queue.popleft()
                if depth >= max_hops:
                    continue
                for nxt, edge, forward in self._neighbors(curr):
                    step = best[curr] * decay * min(1.0, edge.weight / 1.5)
                    new_path = path + [self._arrow(edge, forward), self.nodes[nxt]["label"]]
                    for chunk_id in edge.chunk_ids:
                        credit(chunk_id, nxt, step, new_path)
                    if step > best.get(nxt, 0.0):
                        best[nxt] = step
                        queue.append((nxt, depth + 1, new_path))
            for node, score in best.items():
                entity_scores[node] += score
                if node != seed:
                    for chunk_id in self.nodes[node]["chunks"]:
                        credit(chunk_id, node, score * 0.5, [])

        hits: list[GraphTraversalHit] = []
        for chunk_id, parts in chunk_scores.items():
            ranked = sorted(parts.items(), key=lambda kv: (-kv[1][0], kv[0]))
            score = sum(
                value * max(1.0, entity_scores.get(node, 0.0)) / (rank + 1)
                for rank, (node, (value, _)) in enumerate(ranked)
            )
            path = max((p for _, p in parts.values()), key=len, default=[])
            hits.append(GraphTraversalHit(chunk_id=chunk_id, score=score, path=path))
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits

    def detect_communities(self, iterations: int = 8) -> dict[int, list[str]]:
        """Deterministic label propagation community detection over the knowledge graph."""
        labels = {cid: idx for idx, cid in enumerate(sorted(self.nodes))}
        nodes_sorted = sorted(self.nodes)

        for _ in range(iterations):
            changed = False
            for node in nodes_sorted:
                neighbor_weights: Counter[int] = Counter()
                for e in self.adj.get(node, []):
                    neighbor_weights[labels[e.target]] += e.weight
                for e in self.rev_adj.get(node, []):
                    neighbor_weights[labels[e.source]] += e.weight
                if not neighbor_weights:
                    continue
                best_label = min(
                    neighbor_weights.keys(),
                    key=lambda lbl: (-neighbor_weights[lbl], lbl),
                )
                if best_label != labels[node]:
                    labels[node] = best_label
                    changed = True
            if not changed:
                break

        communities: dict[int, list[str]] = defaultdict(list)
        for cid, lbl in labels.items():
            communities[lbl].append(self.nodes[cid]["label"])
        return {
            idx: sorted(members)
            for idx, (_, members) in enumerate(sorted(communities.items()))
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [
                {"id": cid, "label": info["label"], "chunks": sorted(info["chunks"])}
                for cid, info in sorted(self.nodes.items())
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "weight": round(e.weight, 2),
                    "chunks": sorted(e.chunk_ids),
                }
                for e in self.edge_index.values()
            ],
            "communities": self.detect_communities(),
        }
