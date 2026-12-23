"""Measures the answer check on 40 claims about each set of docs, half of them false.

    python benchmarks/claims.py django django/docs                      # comparing words
    python benchmarks/claims.py django django/docs --judge qwen2.5:3b   # asking a model

The docs are the same as for run.py.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from run import DOCS, HERE  # also makes graph_rag importable

from graph_rag import HybridGraphRetriever, check_answer
from graph_rag.loader import Library
from graph_rag.models import Judge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DOCS)
    parser.add_argument("docs", help="path to that documentation")
    parser.add_argument("--judge", metavar="MODEL")
    parser.add_argument("--model-url", metavar="URL", default="http://localhost:11434/v1")
    args = parser.parse_args()

    retriever = HybridGraphRetriever()
    Library(retriever, [args.docs]).refresh()
    judge = Judge(args.model_url, args.judge) if args.judge else None
    items = json.loads((HERE / f"{args.name}_claims.json").read_text(encoding="utf-8"))
    counts: Counter[tuple[bool, str]] = Counter()
    for item in items:
        [claim] = check_answer(item["claim"], retriever, judge=judge).claims
        counts[item["true"], claim.status] += 1
        if (claim.status == "SUPPORTED") != item["true"]:
            print(f"{'true ' if item['true'] else 'false'}  {claim.status:16}  {item['claim']}  {claim.reason}")

    print("\n| claims | supported | partly | not supported |\n|---|---|---|---|")
    for truth in (True, False):
        cells = [str(counts[truth, status]) for status in ("SUPPORTED", "WEAKLY_SUPPORTED", "UNSUPPORTED")]
        print(f"| {'true' if truth else 'false'} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
