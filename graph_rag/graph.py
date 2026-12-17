from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from graph_rag.ingest import Triple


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
        weight = 1.5 if not triple.relation.startswith("CO_OCCURS") else 0.5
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

    def match_seed_entities(self, query: str) -> list[str]:
        q_low = query.lower()
        q_tokens = set(q_low.split())
        scored: list[tuple[float, str]] = []
        for cid, info in self.nodes.items():
            label_low = info["label"].lower()
            if cid in q_low:
                scored.append((3.0 + len(cid) * 0.05, cid))
            else:
                ent_tokens = set(cid.split())
                overlap = len(q_tokens & ent_tokens)
                if overlap > 0:
                    scored.append((overlap / max(1, len(ent_tokens)), cid))
        scored.sort(reverse=True)
        return [cid for _, cid in scored[:6]]

    def traverse_multi_hop(
        self, seed_entities: list[str], max_hops: int = 2, decay: float = 0.65
    ) -> list[GraphTraversalHit]:
        """BFS/beam propagation from seed entities across undirected/directed edges to surface bridge chunks."""
        if not seed_entities:
            return []

        best_chunk_scores: dict[str, tuple[float, list[str]]] = {}
        queue: deque[tuple[str, int, float, list[str]]] = deque()
        visited_best: dict[str, float] = {}

        for seed in seed_entities:
            if seed not in self.nodes:
                continue
            label = self.nodes[seed]["label"]
            queue.append((seed, 0, 1.0, [label]))
            visited_best[seed] = 1.0
            for cid in self.nodes[seed]["chunks"]:
                prev = best_chunk_scores.get(cid)
                if prev is None or 1.0 > prev[0]:
                    best_chunk_scores[cid] = (1.0, [label])

        while queue:
            curr, depth, score, path = queue.popleft()
            if depth >= max_hops:
                continue

            neighbors: list[tuple[str, GraphEdge]] = []
            for e in self.adj.get(curr, []):
                neighbors.append((e.target, e))
            for e in self.rev_adj.get(curr, []):
                neighbors.append((e.source, e))

            for nxt, edge in neighbors:
                step_score = score * decay * min(2.0, edge.weight)
                nxt_label = self.nodes[nxt]["label"]
                rel_tag = edge.relation.split(":")[-1]
                new_path = path + [f"--[{rel_tag}]-->", nxt_label]

                for cid in edge.chunk_ids | self.nodes[nxt]["chunks"]:
                    prev = best_chunk_scores.get(cid)
                    if prev is None or step_score > prev[0]:
                        best_chunk_scores[cid] = (step_score, new_path)

                if step_score > visited_best.get(nxt, 0.0) and step_score >= 0.15:
                    visited_best[nxt] = step_score
                    queue.append((nxt, depth + 1, step_score, new_path))

        hits = [
            GraphTraversalHit(chunk_id=cid, score=sc, path=p)
            for cid, (sc, p) in best_chunk_scores.items()
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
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
