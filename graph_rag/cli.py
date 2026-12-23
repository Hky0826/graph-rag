from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from graph_rag import __version__, demo
from graph_rag.embeddings import EmbeddingServer
from graph_rag.graph import GraphEdge
from graph_rag.loader import Library
from graph_rag.mcp import McpServer
from graph_rag.retriever import HybridGraphRetriever
from graph_rag.server import create_server
from graph_rag.verifier import GroundingReport, check_answer


def load(args: argparse.Namespace) -> tuple[HybridGraphRetriever, Library | None]:
    embed = EmbeddingServer(args.embed_url, args.semantic) if args.semantic else None
    if not args.paths:
        print("No path given, using the demo documents.", file=sys.stderr)
        return demo.demo_retriever(embed), None
    retriever = HybridGraphRetriever(embed)
    library = Library(retriever, args.paths)
    library.refresh()
    if not retriever.chunks:
        raise ValueError(f"found no Markdown, reStructuredText or text in {', '.join(args.paths)}")
    print(
        f"Indexed {len(library)} {'file' if len(library) == 1 else 'files'}: "
        f"{len(retriever.chunks)} passages, {len(retriever.graph.nodes)} names.",
        file=sys.stderr,
    )
    retriever.embed_passages()
    return retriever, library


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

    documents = argparse.ArgumentParser(add_help=False)
    documents.add_argument("--semantic", metavar="MODEL", help="also search by meaning, using this embedding model")
    documents.add_argument(
        "--embed-url",
        metavar="URL",
        default="http://localhost:11434/v1",
        help="OpenAI-style server that runs the model (default: a local Ollama)",
    )

    def add_paths(p: argparse.ArgumentParser) -> None:  # last, so that a question or answer comes first
        p.add_argument("paths", nargs="*", help="files or folders to index (default: a small demo)")

    commands.add_parser("demo", help="run one search and one answer check on the demo documents")

    p = commands.add_parser("serve", parents=[documents], help="open the web explorer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    add_paths(p)

    p = commands.add_parser("query", parents=[documents], help="search from the terminal")
    p.add_argument("question")
    p.add_argument("-k", "--top-k", type=int, default=5)
    p.add_argument("--json", action="store_true")
    add_paths(p)

    p = commands.add_parser("verify", parents=[documents], help="check an answer; exits with 1 if a claim is unsupported")
    p.add_argument("answer", help="the answer, @file to read a file, or - for standard input")
    p.add_argument("--json", action="store_true")
    add_paths(p)

    p = commands.add_parser("mcp", parents=[documents], help="serve the documents to a coding assistant over MCP (stdio)")
    add_paths(p)

    args = parser.parse_args(argv)
    try:
        retriever, library = (demo.demo_retriever(), None) if args.command == "demo" else load(args)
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
        McpServer(retriever, __version__, library).serve()
        return 0

    source = ", ".join(args.paths) or "demo"
    server = create_server(retriever, args.host, args.port, source, library)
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
