from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from graph_rag.retriever import HybridGraphRetriever
from graph_rag.verifier import verify_answer_grounding


def create_server(
    retriever: HybridGraphRetriever, host: str = "127.0.0.1", port: int = 8095
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                raw = _UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/graph":
                self._send_json(200, retriever.graph.to_dict())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            path = urlparse(self.path).path
            if path == "/api/query":
                q = str(body.get("query", ""))
                top_k = int(body.get("top_k", 5))
                hits = retriever.search(q, top_k=top_k)
                resp: dict[str, Any] = {"hits": [h.to_dict() for h in hits]}
                if "answer" in body:
                    resp["verification"] = verify_answer_grounding(str(body["answer"]), hits).to_dict()
                self._send_json(200, resp)
                return
            self._send_json(404, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)


_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>graph-rag Knowledge Graph & Grounding Explorer</title>
  <style>
    body { font-family: ui-sans-serif, system-ui, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }
    h1 { margin:0 0 12px; font-size:22px; }
    .row { display:grid; grid-template-columns:1.1fr 0.9fr; gap:16px; }
    .card { background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }
    input, textarea { width:100%; background:#0f172a; border:1px solid #334155; color:#e2e8f0; padding:8px; border-radius:6px; margin-bottom:8px; }
    button { background:#38bdf8; color:#082f49; border:0; padding:8px 14px; border-radius:6px; font-weight:700; cursor:pointer; }
    .hit { border-left:3px solid #38bdf8; padding:8px 10px; margin-top:8px; background:#0f172a; border-radius:4px; font-size:13px; }
    .SUPPORTED { color:#10b981; } .WEAKLY_SUPPORTED { color:#f59e0b; } .UNSUPPORTED { color:#ef4444; }
  </style>
</head>
<body>
  <h1>graph-rag Knowledge Graph & Claim Grounding Explorer</h1>
  <div class="row">
    <div class="card">
      <h3>Hybrid Multi-Hop Query + Claim Verifier</h3>
      <input id="q" value="How does AuroraRouter protect BillingDB?" />
      <textarea id="ans" rows="3">AuroraRouter uses TokenVault to protect BillingDB [chunk:doc1#c1].</textarea>
      <button onclick="runQuery()">Run 3-Way Hybrid Search & Verify</button>
      <div id="results"></div>
    </div>
    <div class="card">
      <h3>Knowledge Graph Communities & Relations</h3>
      <pre id="graph" style="font-size:12px;overflow:auto;max-height:520px;">Loading...</pre>
    </div>
  </div>
  <script>
    async function loadGraph() {
      const r = await fetch('/api/graph');
      document.getElementById('graph').textContent = JSON.stringify(await r.json(), null, 2);
    }
    async function runQuery() {
      const r = await fetch('/api/query', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({ query: document.getElementById('q').value, answer: document.getElementById('ans').value, top_k: 4 })
      });
      const d = await r.json();
      let html = '<h4>Retrieved Chunks</h4>' + d.hits.map(h =>
        '<div class="hit"><strong>' + h.chunk_id + '</strong> (' + h.channels.join('+') + ', rrf=' + h.rrf_score + ')<br/>' +
        (h.graph_path.length ? '<small style="color:#38bdf8">Path: ' + h.graph_path.join(' ') + '</small><br/>' : '') + h.text + '</div>'
      ).join('');
      if (d.verification) {
        html += '<h4>Grounding Score: ' + (d.verification.grounding_score * 100).toFixed(1) + '%</h4>' +
          d.verification.claims.map(c => '<div class="hit"><strong class="' + c.status + '">' + c.status + '</strong>: ' + c.sentence + '<br/><small>' + c.reason + '</small></div>').join('');
      }
      document.getElementById('results').innerHTML = html;
    }
    loadGraph();
  </script>
</body>
</html>"""
