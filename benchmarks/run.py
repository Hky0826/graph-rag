"""Measures each search channel, alone and combined.

    python benchmarks/run.py                              # 20 pages about a made-up platform
    python benchmarks/run.py django django/docs           # real documentation
    python benchmarks/run.py django django/docs --semantic all-minilm

The real documentation, with the versions the questions were written for:
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from graph_rag import HybridGraphRetriever  # noqa: E402
from graph_rag.embeddings import EmbeddingServer  # noqa: E402
from graph_rag.loader import Library  # noqa: E402

DOCS = {
    "flask": "github.com/pallets/flask, tag 3.1.3, docs",
    "django": "github.com/django/django, tag 5.2, docs",
    "kubernetes": "github.com/kubernetes/website, commit 8aa6b01d, content/en/docs",
    "fastapi": "github.com/fastapi/fastapi, tag 0.115.0, docs/en/docs",
}


def table(retriever: HybridGraphRetriever, questions: list[dict], depths: tuple[int, ...], score) -> None:
    variants: dict[str, dict[str, float] | None] = {"keyword": {"keyword": 1.0}, "graph": {"graph": 1.0}}
    if retriever.embed:
        variants["semantic"] = {"semantic": 1.0}
    variants["together, default weights"] = None
    print("| | " + " | ".join(f"top {k}" for k in depths) + " |")
    print("|---|" + "---|" * len(depths))
    for name, weights in variants.items():
        cells = []
        for k in depths:
            values = []
            for item in questions:
                found = {h.doc_id for h in retriever.search(item["question"], top_k=k, weights=weights)}
                values.append(score(found, set(item["relevant"])))
            cells.append(f"{sum(values) / len(values):.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


def main() -> None:
    where = "\n".join(f"  {name:11} {place}" for name, place in DOCS.items())
    parser = argparse.ArgumentParser(
        description=f"{__doc__}\n{where}", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", nargs="?", choices=DOCS, help="which question set to use")
    parser.add_argument("docs", nargs="?", help="path to that documentation")
    parser.add_argument("--semantic", metavar="MODEL", help="add an embedding model")
    parser.add_argument("--embed-url", metavar="URL", default="http://localhost:11434/v1")
    args = parser.parse_args()
    if args.name and not args.docs:
        parser.error(f"give the path to {DOCS[args.name]}")

    embed = EmbeddingServer(args.embed_url, args.semantic) if args.semantic else None
    retriever = HybridGraphRetriever(embed)
    Library(retriever, [args.docs or str(HERE / "platform")]).refresh()
    questions = json.loads((HERE / f"{args.name or 'platform'}_questions.json").read_text(encoding="utf-8"))
    if args.name:
        print(f"Share of {len(questions)} questions with a right page among the first results\n")
        table(retriever, questions, (1, 3, 5), lambda found, right: bool(found & right))
    else:
        print(f"Share of the needed pages found, averaged over {len(questions)} questions\n")
        table(retriever, questions, (3, 5), lambda found, right: len(found & right) / len(right))


if __name__ == "__main__":
    main()
