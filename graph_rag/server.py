from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from graph_rag.retriever import HybridGraphRetriever
from graph_rag.verifier import verify_answer_grounding

_UI_PATH = Path(__file__).parent / "static" / "index.html"
MAX_BODY_BYTES = 1_000_000
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def create_server(
    retriever: HybridGraphRetriever, host: str = "127.0.0.1", port: int = 8095
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, raw: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, code: int, payload: Any) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

        def _host_allowed(self) -> bool:
            # On a loopback server, reject other host names (DNS rebinding could read your docs).
            if host not in _LOOPBACK:
                return True
            name = urlparse(f"//{self.headers.get('Host', '')}").hostname
            if name in _LOOPBACK:
                return True
            self._send_json(403, {"error": "unexpected Host header"})
            return False

        def do_GET(self) -> None:
            if not self._host_allowed():
                return
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, _UI_PATH.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/graph":
                self._send_json(200, retriever.graph.to_dict())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._host_allowed():
                return
            if urlparse(self.path).path != "/api/query":
                self._send_json(404, {"error": "not found"})
                return
            # Requiring JSON stops other websites from posting to a local server without CORS.
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("body is empty or too large")
                body = json.loads(self.rfile.read(length))
                query = str(body["query"])
                top_k = max(1, min(50, int(body.get("top_k", 5))))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                self._send_json(400, {"error": f"bad request: {exc}"})
                return

            hits = retriever.search(query, top_k=top_k)
            resp: dict[str, Any] = {
                "hits": [h.to_dict() for h in hits],
                "connections": retriever.connections(query),
            }
            if body.get("answer"):
                resp["verification"] = verify_answer_grounding(str(body["answer"]), hits).to_dict()
            self._send_json(200, resp)

    return ThreadingHTTPServer((host, port), Handler)
