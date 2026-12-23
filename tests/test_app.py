import io
import json
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from graph_rag.cli import main
from graph_rag.demo import ANSWER, demo_retriever
from graph_rag.models import EmbeddingServer, Judge
from graph_rag.github import fetch as fetch_docs
from graph_rag.loader import Library, find_documents, locate
from graph_rag.mcp import MODERN, TOOLS, McpServer
from graph_rag.retriever import HybridGraphRetriever
from graph_rag.server import FILES, create_server


@pytest.fixture(scope="module")
def url():
    server = create_server(demo_retriever(), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def fetch(url, data=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, data, headers or {})) as response:
        body = response.read()
        return json.loads(body) if "json" in response.headers["Content-Type"] else body


def test_pages_and_api(url):
    for path in FILES:
        assert fetch(url + path)
    overview = fetch(url + "/api/overview")
    assert overview["files"] == 5
    found = fetch(url + "/api/search?q=How+does+AuroraRouter+protect+BillingDB")
    assert found["connections"] and found["passages"][0]["where"] == "gateway.md:3"
    assert fetch(url + "/api/entity?id=tokenvault")["label"] == "TokenVault"
    page = fetch(url + "/api/page?id=gateway.md")
    assert page["passages"][0]["line"] == 3
    checked = fetch(url + "/api/check", json.dumps({"answer": ANSWER}).encode())
    assert [c["status"] for c in checked["claims"]] == ["SUPPORTED", "UNSUPPORTED", "SUPPORTED"]


@pytest.mark.parametrize(
    "path, data, headers, status",
    [
        ("/api/check", b"not json", {}, 400),
        ("/api/check", b"[]", {}, 400),
        ("/api/check", b'{"answer": 3}', {}, 400),
        ("/api/entity?id=nope", None, {}, 404),
        ("/api/page?id=nope", None, {}, 404),
        ("/../cli.py", None, {}, 404),
        ("/api/overview", None, {"Host": "evil.example"}, 403),
    ],
)
def test_bad_requests(url, path, data, headers, status):
    with pytest.raises(urllib.error.HTTPError) as error:
        fetch(url + path, data, headers)
    assert error.value.code == status


def test_folders_skip_hidden_and_unrelated_files(tmp_path):
    (tmp_path / "a.md").write_text("Alpha uses Beta.")
    (tmp_path / "b.py").write_text("x = 1")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.md").write_text("Hidden.")
    assert [doc_id for doc_id, _ in find_documents(locate([str(tmp_path)]))] == ["a.md"]


def test_library_follows_the_files(tmp_path):
    (tmp_path / "a.md").write_text("The lantern is green.")
    (tmp_path / "b.md").write_text("The kettle is on.")
    r = HybridGraphRetriever()
    library = Library(r, [str(tmp_path)])
    assert library.refresh() and not library.refresh()
    (tmp_path / "a.md").write_text("The lantern is now purple.")
    (tmp_path / "b.md").unlink()
    (tmp_path / "c.md").write_text("A new teapot.")
    assert library.refresh(every=60) is False
    assert library.refresh()
    assert r.search("lantern")[0].text == "The lantern is now purple."
    assert sorted(r.doc_ids) == ["a.md", "c.md"]


@pytest.fixture
def model_server():
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/chat/completions"):
                said = "<think>No, wait.</think>\nYes." if "TokenVault" in request["messages"][0]["content"] else "Hm"
                self.reply(200, json.dumps({"choices": [{"message": {"content": said}}]}).encode())
                return
            asked.append(request["input"])
            failed = request["model"] == "missing"
            # Out of order on purpose: the index says which vector is whose.
            data = [{"index": i, "embedding": [len(t), 1.0]} for i, t in enumerate(request["input"])][::-1]
            body = b"model not found" if failed else json.dumps({"data": data}).encode()
            self.reply(404 if failed else 200, body)

        def reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", asked
    server.shutdown()
    server.server_close()


def test_embeddings_are_batched_and_remembered(model_server, tmp_path):
    url, asked = model_server
    texts = ["x" * n for n in range(1, 101)]
    for _ in range(2):
        vectors = EmbeddingServer(url, "small", tmp_path / "v.db")(texts)
        assert [v[0] for v in vectors] == list(range(1, 101))
    assert [len(batch) for batch in asked] == [64, 36]


def test_embedding_errors_say_what_happened(model_server, tmp_path):
    with pytest.raises(ConnectionError, match="404: model not found"):
        EmbeddingServer(model_server[0], "missing", tmp_path / "v.db")(["a"])
    with pytest.raises(ConnectionError, match="no answer from"):
        EmbeddingServer("http://127.0.0.1:9", "small", tmp_path / "v.db")(["a"])


def test_judge_reads_one_word_from_the_reply(model_server):
    judge = Judge(model_server[0], "small")
    assert judge("It signs.", ["TokenVault signs."]) == "yes"
    assert judge("It signs.", ["Nothing."]) == "unknown"


def test_explorer_asks_the_judge_only_when_told_to(model_server):
    server = create_server(demo_retriever(), port=0, judge=Judge(model_server[0], "small"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert fetch(url + "/api/overview")["judge"] is True
        body = {"answer": "TokenVault does something nobody wrote down."}
        statuses = [
            fetch(url + "/api/check", json.dumps({**body, "ask": ask}).encode())["claims"][0]["status"]
            for ask in (False, True)
        ]
        assert statuses[0] != "SUPPORTED" and statuses[1] == "SUPPORTED"
    finally:
        server.shutdown()
        server.server_close()


def archive(files):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return out.getvalue()


def test_github_links(tmp_path, monkeypatch):
    calls = []
    body = archive({
        "app-1/docs/guide.md": "The lantern is green.",
        "app-1/docs/logo.png": "x",
        "app-1/README.md": "Read me.",
        "app-1/../../evil.md": "Out.",
    })

    class Response(io.BytesIO):
        headers = {"ETag": '"one"'}

    def urlopen(request, timeout):
        calls.append((request.full_url, request.get_header("If-none-match")))
        if len(calls) == 2:
            raise urllib.error.HTTPError(request.full_url, 304, "same", {}, None)
        if len(calls) == 3:
            raise urllib.error.URLError("offline")
        return Response(body)

    monkeypatch.setattr("graph_rag.github.urllib.request.urlopen", urlopen)
    for _ in range(3):  # downloaded, then unchanged, then offline
        name, folder = fetch_docs("https://github.com/me/app", {".md"}, tmp_path)
        assert name == "app/docs"
        assert [p.name for p in folder.rglob("*")] == ["guide.md"]
    assert calls[0] == ("https://codeload.github.com/me/app/tar.gz/HEAD", None)
    assert calls[1][1] == '"one"'
    assert not list(tmp_path.rglob("evil.md"))
    name, page = fetch_docs("https://github.com/me/app/blob/v1/README.md", {".md"}, tmp_path)
    assert (name, page.read_text()) == ("app/README.md", "Read me.")
    for bad in ("https://example.com/docs", "https://github.com/me/app/tree/v1/../.."):
        with pytest.raises((ValueError, FileNotFoundError)):
            fetch_docs(bad, {".md"}, tmp_path)


def test_explorer_reports_a_broken_embedding_server(tmp_path):
    r = demo_retriever(EmbeddingServer("http://127.0.0.1:9", "small", tmp_path / "v.db"))
    server = create_server(r, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(urllib.error.HTTPError) as error:
        fetch(f"http://127.0.0.1:{server.server_address[1]}/api/search?q=token")
    assert error.value.code == 502
    server.shutdown()
    server.server_close()


def test_commands(tmp_path, capsys, monkeypatch):
    (tmp_path / "a.md").write_text("AlphaOne uses BetaTwo for caching.")
    folder = str(tmp_path)
    assert main(["demo"]) == 0
    capsys.readouterr()
    assert main(["query", "What does AlphaOne use?", folder, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"][0]["doc_id"] == "a.md"
    assert main(["verify", "AlphaOne uses BetaTwo for caching.", folder]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO("AlphaOne uses GammaThree for caching."))
    assert main(["verify", "-", folder]) == 1
    with pytest.raises(SystemExit) as stopped:
        main(["query", "x", str(tmp_path / "missing")])
    assert stopped.value.code == 2


def talk(*messages):
    out = io.StringIO()
    lines = [m if isinstance(m, str) else json.dumps({"jsonrpc": "2.0", **m}) for m in messages]
    McpServer(demo_retriever(), "0").serve(io.StringIO("\n".join(lines)), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_with_handshake():
    start, tools, found = talk(
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "search_docs", "arguments": {"query": "TokenVault"}}},
    )
    assert start["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in tools["result"]["tools"]] == [t["name"] for t in TOOLS]
    assert "[chunk:" in found["result"]["content"][0]["text"]


def test_mcp_without_handshake():
    def meta(version):
        return {"_meta": {"io.modelcontextprotocol/protocolVersion": version}}

    discovered, refused = talk(
        {"id": 1, "method": "server/discover", "params": meta(MODERN)},
        {"id": 2, "method": "tools/list", "params": meta("2099-01-01")},
    )
    assert discovered["result"]["supportedVersions"] == [MODERN]
    assert discovered["result"]["resultType"] == "complete"
    assert refused["error"]["data"]["supported"] == [MODERN]


def test_mcp_errors():
    replies = talk(
        "{broken",
        {"id": 1, "method": "nope"},
        {"id": 2, "method": "tools/call", "params": {"name": "nope"}},
        {"id": 3, "method": "tools/call", "params": {"name": "search_docs", "arguments": {}}},
    )
    assert [r.get("error", {}).get("code") for r in replies] == [-32700, -32601, -32602, None]
    assert replies[3]["result"]["isError"]


def test_mcp_reads_a_long_page_in_parts():
    r = HybridGraphRetriever()
    r.index_document("long.md", "# Long\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 100 for i in range(60)))
    server = McpServer(r, "0")
    first = server._call("read_page", "long.md")
    where = first.rsplit("Read ", 1)[1].split(" for")[0]
    assert "Paragraph 0." in first and "Paragraph 59." not in first
    assert "Paragraph 59." in server._call("read_page", where)
    assert "no file" in server._call("read_page", "other.md")
