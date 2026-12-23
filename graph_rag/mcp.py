"""An MCP server over stdio, so that coding assistants can search the indexed documents.

MCP on stdio is one JSON-RPC message per line. This speaks both the 2026-07-28 revision, where
every request stands alone, and the older ones that open with an `initialize` handshake.
"""
from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from graph_rag.loader import Library
from graph_rag.retriever import HybridGraphRetriever
from graph_rag.verifier import Asker, check_answer

MODERN = "2026-07-28"
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
PAGE_LIMIT = 20_000  # characters
META = "io.modelcontextprotocol/"


def _tool(name: str, description: str, argument: str, meaning: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {argument: {"type": "string", "description": meaning}},
            "required": [argument],
        },
        "annotations": {"readOnlyHint": True},
    }


TOOLS = [
    _tool(
        "search_docs",
        "Search the indexed documentation. Returns passages with their file, line and chunk id.",
        "query",
        "A question or keywords",
    ),
    _tool(
        "read_page",
        "Read a page of the documentation, when a passage from search_docs is not enough.",
        "file",
        "The file as search_docs shows it. Add a line number, as in guide.md:40, to start there",
    ),
    _tool(
        "find_connections",
        "Show how the things named in a question are related according to the documentation, "
        "such as which service depends on which. Name at least two.",
        "question",
        "A question that names two or more things, spelled as in the documentation",
    ),
    _tool(
        "check_answer",
        "Check a drafted answer against the documentation. Reports sentences whose numbers, names "
        "or citations are not backed by it. Cite passages as [chunk:ID].",
        "answer",
        "The answer to check",
    ),
]


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code, self.data = code, data


class McpServer:
    def __init__(
        self,
        retriever: HybridGraphRetriever,
        version: str,
        library: Library | None = None,
        judge: Asker | None = None,
    ) -> None:
        self.retriever = retriever
        self.library = library
        self.judge = judge
        self.info = {"name": "graph-rag", "version": version}

    def _call(self, name: str, text: str) -> str:
        r = self.retriever
        if self.library:
            self.library.refresh(every=2)
        if name == "search_docs":
            hits = r.search(text, top_k=6)
            return "\n\n".join(
                f"{h.doc_id}:{h.line}  {h.section}  [chunk:{h.chunk_id}]\n{h.text}" for h in hits
            ) or "Nothing found."
        if name == "read_page":
            return self._page(text.strip())
        if name == "find_connections":
            chains = []
            for path in r.connections(text):
                steps = [r.describe(edge) for edge in path]
                chains.append(
                    "\n".join(f"{s['source']} {s['relation']} {s['target']}  ({s['where'][0]})" for s in steps)
                )
            return "\n\n".join(chains) or "The documentation does not link these."
        report = check_answer(text, r, judge=self.judge)
        return "\n".join(
            f"{c.status}: {c.sentence}" + (f"\n  {c.reason}" if c.reason else "") for c in report.claims
        ) or "There is nothing to check."

    def _page(self, where: str) -> str:
        doc_id, _, line = where.rpartition(":")
        if not (doc_id and line.isdigit()):
            doc_id, line = where, "1"
        passages = self.retriever.passages(doc_id)
        if not passages:
            return f"There is no file called {doc_id}."
        # The last passage that starts at or before the line, and everything after it.
        first = max((i for i, c in enumerate(passages) if c.line <= int(line)), default=0)
        section, parts, size = None, [], 0
        for c in passages[first:]:
            if size > PAGE_LIMIT:
                parts.append(f"The page goes on. Read {doc_id}:{c.line} for the rest.")
                break
            if c.section != section:
                section = c.section
                parts.append(f"## {section}")
            parts.append(c.text)
            size += len(c.text)
        return "\n\n".join(parts)

    def _result(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        capabilities = {"tools": {}}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            version = wanted if wanted in LEGACY else LEGACY[0]
            return {"protocolVersion": version, "capabilities": capabilities, "serverInfo": self.info}
        if method == "ping":
            return {}
        if method == "server/discover":
            return {
                "supportedVersions": [MODERN],
                "capabilities": capabilities,
                "ttlMs": 0,
                "cacheScope": "private",
            }
        if method == "tools/list":
            return {"tools": TOOLS, "ttlMs": 0, "cacheScope": "private"}
        if method == "tools/call":
            tool = next((t for t in TOOLS if t["name"] == params.get("name")), None)
            if tool is None:
                raise RpcError(-32602, f"unknown tool: {params.get('name')}")
            argument = tool["inputSchema"]["required"][0]
            text = (params.get("arguments") or {}).get(argument)
            if not isinstance(text, str) or not text.strip():
                message = f"{argument} must be a non-empty string"
                return {"content": [{"type": "text", "text": message}], "isError": True}
            try:
                answer, failed = self._call(tool["name"], text), False
            except OSError as error:  # the embedding server or the disk
                answer, failed = str(error), True
            return {"content": [{"type": "text", "text": answer}], "isError": failed}
        raise RpcError(-32601, f"unknown method: {method}")

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Answers one message. Notifications get no answer."""
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        if "id" not in message:
            return None
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        version = (params.get("_meta") or {}).get(f"{META}protocolVersion")
        try:
            if version is not None and version != MODERN:
                supported = {"supported": [MODERN], "requested": version}
                raise RpcError(-32022, "unsupported protocol version", supported)
            result = self._result(message["method"], params)
            if version is not None:
                result = {"resultType": "complete", "_meta": {f"{META}serverInfo": self.info}, **result}
            reply["result"] = result
        except RpcError as error:
            reply["error"] = {"code": error.code, "message": str(error)}
            if error.data is not None:
                reply["error"]["data"] = error.data
        return reply

    def serve(self, source: TextIO = sys.stdin, sink: TextIO = sys.stdout) -> None:
        for line in source:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                error = {"code": -32700, "message": "parse error"}
                reply: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": error}
            else:
                reply = self.handle(message)
            if reply is not None:
                sink.write(json.dumps(reply) + "\n")
                sink.flush()
