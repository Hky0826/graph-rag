from __future__ import annotations

import argparse
import sys

from graph_rag.retriever import HybridGraphRetriever
from graph_rag.server import create_server
from graph_rag.verifier import verify_answer_grounding


def build_demo_retriever() -> HybridGraphRetriever:
    r = HybridGraphRetriever()
    r.index_document(
        "arch-gateway",
        "# Gateway Security\nAuroraRouter uses TokenVault for request signing.\nTokenVault employs ChaCha20 encryption with 256 bit keys.",
    )
    r.index_document(
        "arch-storage",
        "# Storage Layer\nTokenVault mitigates ReplayStorm attacks on BillingDB.\nBillingDB stores immutable ledger entries with 99.99% durability.",
    )
    return r


def run_demo() -> int:
    r = build_demo_retriever()
    comms = r.graph.detect_communities()
    print(f"Indexed {len(r.chunks)} chunks, {len(r.graph.nodes)} entities, {len(r.graph.edge_index)} edges, {len(comms)} communities")

    query = "How does AuroraRouter protect BillingDB?"
    hits = r.search(query, top_k=3, max_hops=2)
    print(f"\nQuery: {query}")
    for h in hits:
        print(f"  [{h.chunk_id}] rrf={h.rrf_score:.4f} channels={h.channels} path={' '.join(h.graph_path)}")

    grounded_answer = (
        "AuroraRouter uses TokenVault for request signing [chunk:arch-gateway#c1]. "
        "TokenVault mitigates ReplayStorm attacks on BillingDB [chunk:arch-storage#c1]."
    )
    hallucinated_answer = (
        "AuroraRouter uses TokenVault for request signing [chunk:arch-gateway#c1]. "
        "BillingDB achieves 42.5% latency reduction via QuantumCache [chunk:arch-storage#c1]."
    )

    rep_ok = verify_answer_grounding(grounded_answer, hits)
    rep_bad = verify_answer_grounding(hallucinated_answer, hits)
    print(f"\nGrounded Answer -> score={rep_ok.grounding_score:.2f}, hallucinations={rep_ok.has_hallucinations}")
    print(f"Hallucinated Answer -> score={rep_bad.grounding_score:.2f}, hallucinations={rep_bad.has_hallucinations}")
    for c in rep_bad.claims:
        print(f"  - {c.status}: {c.reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graph-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run multi-hop GraphRAG + claim grounding demo")
    p_srv = sub.add_parser("serve", help="Start Graph Explorer Web UI")
    p_srv.add_argument("--port", type=int, default=8095)
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo()
    if args.cmd == "serve":
        srv = create_server(build_demo_retriever(), port=args.port)
        print(f"graph-rag UI listening on http://127.0.0.1:{args.port}")
        srv.serve_forever()
    return 1


if __name__ == "__main__":
    sys.exit(main())
