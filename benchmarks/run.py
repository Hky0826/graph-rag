"""Measures each search channel, alone and combined.

    python benchmarks/run.py                       # 20 pages about a made-up platform
    python benchmarks/run.py --flask flask/docs    # Flask's documentation, tag 3.1.3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from graph_rag import HybridGraphRetriever  # noqa: E402
from graph_rag.loader import load_paths  # noqa: E402

VARIANTS = {
    "keyword (BM25)": {"keyword": 1.0},
    "hashed vectors": {"vector": 1.0},
    "graph": {"graph": 1.0},
    "keyword + vectors": {"keyword": 1.0, "vector": 0.3},
    "all three, equal weight": {"keyword": 1.0, "vector": 1.0, "graph": 1.0},
    "all three, default weights": None,
}


def table(retriever: HybridGraphRetriever, questions: list[dict], depths: tuple[int, ...], score) -> None:
    print("| | " + " | ".join(f"top {k}" for k in depths) + " |")
    print("|---|" + "---|" * len(depths))
    for name, weights in VARIANTS.items():
        cells = []
        for k in depths:
            values = []
            for item in questions:
                found = {h.doc_id for h in retriever.search(item["question"], top_k=k, weights=weights)}
                values.append(score(found, set(item["relevant"])))
            cells.append(f"{sum(values) / len(values):.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flask", metavar="DOCS", help="path to the docs folder of a Flask checkout")
    args = parser.parse_args()
    retriever = HybridGraphRetriever()
    load_paths(retriever, [args.flask or str(HERE / "platform")])
    name = "flask" if args.flask else "platform"
    questions = json.loads((HERE / f"{name}_questions.json").read_text(encoding="utf-8"))
    if args.flask:
        print(f"Share of {len(questions)} questions with a right page among the first results\n")
        table(retriever, questions, (1, 3, 5), lambda found, right: bool(found & right))
    else:
        print(f"Share of the needed pages found, averaged over {len(questions)} questions\n")
        table(retriever, questions, (3, 5), lambda found, right: len(found & right) / len(right))


if __name__ == "__main__":
    main()
