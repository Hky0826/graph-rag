"""Compares each retrieval channel with the fused ranking. Run: python benchmarks/run.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from graph_rag import HybridGraphRetriever  # noqa: E402

# (dense, bm25, graph) RRF weights
VARIANTS = {
    "dense only": (1.0, 0.0, 0.0),
    "BM25 only": (0.0, 1.0, 0.0),
    "graph only": (0.0, 0.0, 1.0),
    "dense + BM25": (1.0, 1.0, 0.0),
    "dense + BM25 + graph": (1.0, 1.0, 1.3),
}


def evaluate(k: int = 4) -> dict[str, dict[str, float]]:
    """Recall@k over all questions, split into one-page and multi-page questions."""
    retriever = HybridGraphRetriever()
    for path in sorted((HERE / "corpus").glob("*.md")):
        retriever.index_document(path.stem, path.read_text(encoding="utf-8"))
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))

    results: dict[str, dict[str, float]] = {}
    for name, weights in VARIANTS.items():
        recall: dict[str, list[float]] = {"single": [], "multi": []}
        for item in questions:
            hits = retriever.search(item["question"], top_k=k, weights=weights)
            found = {h.doc_id for h in hits}
            relevant = set(item["relevant"])
            recall["single" if len(relevant) == 1 else "multi"].append(len(found & relevant) / len(relevant))
        everything = recall["single"] + recall["multi"]
        results[name] = {
            "single": sum(recall["single"]) / len(recall["single"]),
            "multi": sum(recall["multi"]) / len(recall["multi"]),
            "all": sum(everything) / len(everything),
        }
    return results


if __name__ == "__main__":
    for k in (3, 5):
        print(f"\n| Recall@{k} | one page | several pages | all |\n|---|---|---|---|")
        for name, row in evaluate(k).items():
            print(f"| {name} | {row['single']:.2f} | {row['multi']:.2f} | {row['all']:.2f} |")
