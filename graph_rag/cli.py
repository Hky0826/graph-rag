from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from graph_rag.loader import load_paths
from graph_rag.retriever import HybridGraphRetriever
from graph_rag.server import create_server
from graph_rag.verifier import verify_answer_grounding

DEMO_DOCS = {
    "arch-gateway": "# Gateway Security\nAuroraRouter uses TokenVault for request signing.\n"
    "TokenVault employs ChaCha20 encryption with 256 bit keys.",
    "arch-storage": "# Storage Layer\nTokenVault mitigates ReplayStorm attacks on BillingDB.\n"
    "BillingDB stores immutable ledger entries with 99.99% durability.",
    "arch-ledger": "# Ledger Pipeline\nBillingDB depends on LedgerQueue.\n"
    "LedgerQueue runs on StreamCore with 3 replicas.",
    "ops-search": "# Search\nCatalogSearch uses VectorShard. VectorShard runs on StreamCore.",
    "ops-alerts": "# Alerting\nPagerHub calls SlackRelay. SlackRelay depends on CatalogSearch.",
}


def build_demo_retriever() -> HybridGraphRetriever:
    r = HybridGraphRetriever()
    for doc_id, text in DEMO_DOCS.items():
        r.index_document(doc_id, text)
    return r


def run_demo() -> int:
    r = build_demo_retriever()
    comms = r.graph.detect_communities()
    print(f"Indexed {len(r.chunks)} chunks, {len(r.graph.nodes)} entities, {len(r.graph.edge_index)} edges, {len(comms)} communities")

    query = "How does AuroraRouter protect BillingDB?"
    hits = r.search(query, top_k=3)
    print(f"\nQuery: {query}")
    for path in r.connections(query):
        print(f"  connection: {' '.join(path)}")
    for h in hits:
        print(f"  [{h.chunk_id}] rrf={h.rrf_score:.4f} channels={h.channels}")

    answers = {
        "Grounded": "AuroraRouter uses TokenVault for request signing [chunk:arch-gateway#c1]. "
        "TokenVault mitigates ReplayStorm attacks on BillingDB [chunk:arch-storage#c1].",
        "Hallucinated": "AuroraRouter uses TokenVault for request signing [chunk:arch-gateway#c1]. "
        "BillingDB achieves 42.5% latency reduction via QuantumCache [chunk:arch-storage#c1].",
    }
    for name, answer in answers.items():
        report = verify_answer_grounding(answer, hits)
        print(f"\n{name} answer -> score={report.grounding_score:.2f}, hallucinations={report.has_hallucinations}")
        for c in report.claims:
            print(f"  - {c.status}: {c.reason}")
    return 0


def _retriever_for(paths: list[str]) -> HybridGraphRetriever:
    if not paths:
        return build_demo_retriever()
    r = HybridGraphRetriever()
    count = load_paths(r, paths)
    if not r.chunks:
        raise SystemExit(f"no text found in {paths} ({count} files)")
    print(
        f"Indexed {count} files: {len(r.chunks)} chunks, {len(r.graph.nodes)} entities, "
        f"{len(r.graph.edge_index)} edges",
        file=sys.stderr,
    )
    return r


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graph-rag", description="Knowledge-graph hybrid retrieval over your documents.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the built-in example")

    p_query = sub.add_parser("query", help="search files or folders")
    p_query.add_argument("question")
    p_query.add_argument("paths", nargs="*", help="markdown/text files or folders (default: demo corpus)")
    p_query.add_argument("-k", "--top-k", type=int, default=5)
    p_query.add_argument("--json", action="store_true", help="machine-readable output")

    p_verify = sub.add_parser("verify", help="check an answer against retrieved evidence")
    p_verify.add_argument("question")
    p_verify.add_argument("answer", help="answer text, or @file to read it from a file")
    p_verify.add_argument("paths", nargs="*")
    p_verify.add_argument("-k", "--top-k", type=int, default=5)

    p_srv = sub.add_parser("serve", help="start the web explorer")
    p_srv.add_argument("paths", nargs="*")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8095)

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo()

    try:
        r = _retriever_for(args.paths)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    if args.cmd == "query":
        hits = r.search(args.question, top_k=args.top_k)
        paths = r.connections(args.question)
        if args.json:
            print(json.dumps({"connections": paths, "hits": [h.to_dict() for h in hits]}, indent=2))
            return 0
        for path in paths:
            print(f"connection: {' '.join(path)}")
        for h in hits:
            print(f"\n[{h.chunk_id}] {h.section} ({'+'.join(h.channels)})\n{h.text}")
        return 0 if hits else 1

    if args.cmd == "verify":
        answer = args.answer
        if answer.startswith("@"):
            answer = Path(answer[1:]).read_text(encoding="utf-8")
        report = verify_answer_grounding(answer, r.search(args.question, top_k=args.top_k))
        print(json.dumps(report.to_dict(), indent=2))
        return 1 if report.has_hallucinations else 0

    srv = create_server(r, host=args.host, port=args.port)
    print(f"graph-rag explorer on http://{args.host}:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
