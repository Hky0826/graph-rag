from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from graph_rag import __version__, demo
from graph_rag.graph import GraphEdge
from graph_rag.loader import load_paths
from graph_rag.mcp import McpServer
from graph_rag.retriever import HybridGraphRetriever
from graph_rag.server import create_server
from graph_rag.verifier import GroundingReport, check_answer


def load(paths: list[str]) -> HybridGraphRetriever:
    if not paths:
        print("No path given, using the demo documents.", file=sys.stderr)
        return demo.demo_retriever()
    retriever = HybridGraphRetriever()
    files = load_paths(retriever, paths)
    if not retriever.chunks:
        raise ValueError(f"found no Markdown, reStructuredText or text in {', '.join(paths)}")
    print(
        f"Indexed {files} files: {len(retriever.chunks)} passages, {len(retriever.graph.nodes)} names.",
        file=sys.stderr,
    )
    return retriever


def print_search(retriever: HybridGraphRetriever, question: str, top_k: int) -> bool:
    paths = retriever.connections(question)
    for path in paths:
        print("  ".join(_sentence(retriever, edge) for edge in path))
    hits = retriever.search(question, top_k=top_k)
    for hit in hits:
        body = "\n".join("    " + line for line in hit.text.splitlines())
        print(f"\n{hit.doc_id}:{hit.line}  {hit.section}\n{body}")
    return bool(hits)


def _sentence(retriever: HybridGraphRetriever, edge: GraphEdge) -> str:
    d = retriever.describe(edge)
    return f"{d['source']} {d['relation']} {d['target']} ({d['where'][0]})."


def print_report(report: GroundingReport) -> None:
    signs = {"SUPPORTED": "ok  ", "WEAKLY_SUPPORTED": "weak", "UNSUPPORTED": "no  "}
    for claim in report.claims:
        print(f"{signs[claim.status]}  {claim.sentence}")
        if claim.reason:
            print(f"      {claim.reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graph-rag", description="Search your documentation locally.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    paths_help = "files or folders to index (default: a small demo)"

    commands.add_parser("demo", help="run one search and one answer check on the demo documents")

    p = commands.add_parser("serve", help="open the web explorer")
    p.add_argument("paths", nargs="*", help=paths_help)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)

    p = commands.add_parser("query", help="search from the terminal")
    p.add_argument("question")
    p.add_argument("paths", nargs="*", help=paths_help)
    p.add_argument("-k", "--top-k", type=int, default=5)
    p.add_argument("--json", action="store_true")

    p = commands.add_parser("verify", help="check an answer; exits with 1 if a claim is unsupported")
    p.add_argument("answer", help="the answer, @file to read a file, or - for standard input")
    p.add_argument("paths", nargs="*", help=paths_help)
    p.add_argument("--json", action="store_true")

    p = commands.add_parser("mcp", help="serve the documents to a coding assistant over MCP (stdio)")
    p.add_argument("paths", nargs="*", help=paths_help)

    args = parser.parse_args(argv)
    try:
        retriever = demo.demo_retriever() if args.command == "demo" else load(args.paths)
        if args.command == "verify":
            answer = args.answer
            if answer == "-":
                answer = sys.stdin.read()
            elif answer.startswith("@"):
                answer = Path(answer[1:]).read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.command == "demo":
        print(demo.QUESTION)
        print_search(retriever, demo.QUESTION, top_k=2)
        print("\nChecking an answer whose second sentence is made up:\n")
        print_report(check_answer(demo.ANSWER, retriever))
        return 0

    if args.command == "query":
        if args.json:
            hits = [{**asdict(h), "path": [retriever.describe(e) for e in h.path]} for h in
                    retriever.search(args.question, top_k=args.top_k)]
            paths = [[retriever.describe(e) for e in path] for path in retriever.connections(args.question)]
            print(json.dumps({"connections": paths, "hits": hits}, indent=2))
            return 0 if hits else 1
        return 0 if print_search(retriever, args.question, args.top_k) else 1

    if args.command == "verify":
        report = check_answer(answer, retriever)
        if args.json:
            print(json.dumps(asdict(report), indent=2))
        else:
            print_report(report)
        return 1 if report.has_unsupported else 0

    if args.command == "mcp":
        McpServer(retriever, __version__).serve()
        return 0

    source = ", ".join(args.paths) or "demo"
    server = create_server(retriever, args.host, args.port, source)
    print(f"http://{args.host}:{server.server_address[1]}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
