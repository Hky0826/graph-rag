"""The web explorer: a few read-only JSON endpoints and the page that uses them."""
from __future__ import annotations

import json
import re
import sys
import threading
from collections import Counter
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, urlparse

from graph_rag import demo
from graph_rag.ingest import Chunk
from graph_rag.loader import Library
from graph_rag.retriever import HybridGraphRetriever, RetrievalHit
from graph_rag.text import appears_in, stem, tokenize
from graph_rag.verifier import Asker, check_answer

STATIC = Path(__file__).parent / "static"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/map.js": ("map.js", "text/javascript; charset=utf-8"),
    "/plex-sans-400.woff2": ("plex-sans-400.woff2", "font/woff2"),
    "/plex-sans-600.woff2": ("plex-sans-600.woff2", "font/woff2"),
    "/plex-mono-400.woff2": ("plex-mono-400.woff2", "font/woff2"),
}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 1_000_000


class Explorer:
    """Turns retriever results into what the page needs."""

    def __init__(self, retriever: HybridGraphRetriever, source: str, judge: Asker | None = None) -> None:
        self.judge = judge
        self.retriever = retriever
        self.source = source
        self._graph = None
        self._names: dict[str, list[str]] = {}

    def _names_in(self, chunk_id: str) -> list[str]:
        graph = self.retriever.graph
        if graph is not self._graph:  # the documents changed
            self._graph, self._names = graph, {}
            for info in graph.nodes.values():
                for c in info["chunks"]:
                    self._names.setdefault(c, []).append(info["label"])
        return self._names.get(chunk_id, [])

    def _passage(self, item: Chunk | RetrievalHit, query: str = "") -> dict[str, Any]:
        wanted = set(tokenize(query))
        marks = {w for w in set(re.findall(r"[A-Za-z0-9_]+", item.text)) if appears_in(stem(w.lower()), wanted)}
        return {
            "id": item.chunk_id,
            "page": item.doc_id,
            "line": item.line,
            "where": f"{item.doc_id}:{item.line}",
            "title": item.title,
            "section": item.section,
            "text": item.text,
            "marks": sorted(marks),
            "names": self._names_in(item.chunk_id),
            "ranks": getattr(item, "ranks", {}),
        }

    def overview(self) -> dict[str, Any]:
        graph = self.retriever.graph
        clusters = graph.communities()
        busiest = max(graph.nodes, key=lambda n: (len(graph.neighbors(n)), n), default=None)
        return {
            "source": self.source,
            "files": len(self.retriever.doc_ids),
            "passages": len(self.retriever.chunks),
            "names": [
                {"id": n, "label": info["label"], "count": len(info["chunks"])}
                for n, info in graph.nodes.items()
            ],
            "clusters": [c for c in clusters if len(c) > 2],
            "map": graph.neighborhood([busiest] if busiest else [], limit=16),
            "judge": self.judge is not None,
            "example": {"question": demo.QUESTION, "answer": demo.ANSWER} if self.source == "demo" else None,
        }

    def search(self, query: str) -> dict[str, Any]:
        r = self.retriever
        paths = r.connections(query)
        on_path = [n for path in paths[:1] for e in path for n in (e.source, e.target)]
        focus = list(dict.fromkeys(on_path + r.graph.entities_in(query)))
        return {
            "passages": [self._passage(h, query) for h in r.search(query, top_k=8)],
            "connections": [[r.describe(e) for e in path] for path in paths],
            "map": r.graph.neighborhood(focus, limit=max(12, len(focus)), path=paths[0] if paths else ()),
        }

    def page(self, doc_id: str) -> dict[str, Any] | None:
        r = self.retriever
        chunks = r.passages(doc_id)
        if not chunks:
            return None
        names = Counter(name for c in chunks for name in self._names_in(c.chunk_id))
        busiest = [r.graph.canonical(name) for name, _ in names.most_common(3)]
        return {
            "id": doc_id,
            "title": chunks[0].title or doc_id,
            "passages": [self._passage(c) for c in chunks],
            "map": r.graph.neighborhood(busiest, limit=12),
        }

    def entity(self, node: str) -> dict[str, Any] | None:
        r = self.retriever
        if node not in r.graph.nodes:
            return None
        info = r.graph.nodes[node]
        chunks = sorted(
            (r.chunks[c] for c in info["chunks"]),
            key=lambda c: (-c.text.count(info["label"]), c.doc_id, c.line),
        )
        return {
            "label": info["label"],
            "count": len(chunks),
            "relations": [r.describe(e) for _, e in r.graph.neighbors(node)],
            "passages": [self._passage(c, info["label"]) for c in chunks[:12]],
            "map": r.graph.neighborhood([node], limit=12),
        }

    def check(self, answer: str, ask: bool = False) -> dict[str, Any]:
        """Compares words, which is quick, or with `ask` has the language model read the passages."""
        report = check_answer(answer, self.retriever, judge=self.judge if ask else None)
        claims = []
        for claim in report.claims:
            chunk = self.retriever.chunks.get(claim.best_evidence_chunk or "")
            source = self._passage(chunk, claim.sentence) if chunk else None
            claims.append({**asdict(claim), "source": source})
        return {"score": report.grounding_score, "claims": claims}


def create_server(
    retriever: HybridGraphRetriever,
    host: str = "127.0.0.1",
    port: int = 8095,
    source: str = "demo",
    library: Library | None = None,
    judge: Asker | None = None,
) -> ThreadingHTTPServer:
    lock = threading.Lock()  # a refresh must not change the index under a search

    def ask(claim: str, passages: Sequence[str]) -> str:
        lock.release()  # a model can take seconds, and does not touch the index
        try:
            return judge(claim, passages)
        finally:
            lock.acquire()

    explorer = Explorer(retriever, source, ask if judge else None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _answer(self, find: Callable[[str], dict[str, Any] | None], argument: str) -> None:
            try:
                with lock:
                    if library:
                        library.refresh(every=2)
                    found = find(argument)
            except OSError as error:  # the embedding server or the disk
                print(error, file=sys.stderr)
                self._json({"error": str(error)}, 502)
                return
            if found is None:
                self._json({"error": "That is not in these documents."}, 404)
            else:
                self._json({**found, "version": library.version if library else 0})

        def _host_allowed(self) -> bool:
            # A loopback server answers only to loopback names. Otherwise a web page could use
            # DNS rebinding to read the documents.
            if host not in LOOPBACK:
                return True
            if urlparse(f"//{self.headers.get('Host', '')}").hostname in LOOPBACK:
                return True
            self._json({"error": "unexpected Host header"}, 403)
            return False

        def do_GET(self) -> None:
            if not self._host_allowed():
                return
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path in FILES:
                name, content_type = FILES[url.path]
                self._send(200, (STATIC / name).read_bytes(), content_type)
            elif url.path == "/api/version":
                self._answer(lambda _: {}, "")
            elif url.path == "/api/overview":
                self._answer(lambda _: explorer.overview(), "")
            elif url.path == "/api/search":
                self._answer(explorer.search, query.get("q", [""])[0])
            elif url.path == "/api/entity":
                self._answer(explorer.entity, query.get("id", [""])[0])
            elif url.path == "/api/page":
                self._answer(explorer.page, query.get("id", [""])[0])
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._host_allowed():
                return
            if urlparse(self.path).path != "/api/check":
                self._json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("the body is empty or too large")
                body = json.loads(self.rfile.read(length))
                answer = body["answer"]
                if not isinstance(answer, str):
                    raise ValueError("answer must be a string")
            except (ValueError, KeyError, TypeError) as error:
                self._json({"error": f"bad request: {error}"}, 400)
                return
            self._answer(lambda text: explorer.check(text, ask=bool(body.get("ask"))), answer)

    return ThreadingHTTPServer((host, port), Handler)
