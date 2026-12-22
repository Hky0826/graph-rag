import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from graph_rag.cli import main
from graph_rag.demo import ANSWER, demo_retriever
from graph_rag.loader import find_documents
from graph_rag.mcp import MODERN, TOOLS, McpServer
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
    checked = fetch(url + "/api/check", json.dumps({"answer": ANSWER}).encode())
    assert [c["status"] for c in checked["claims"]] == ["SUPPORTED", "UNSUPPORTED", "SUPPORTED"]


@pytest.mark.parametrize(
    "path, data, headers, status",
    [
        ("/api/check", b"not json", {}, 400),
        ("/api/check", b"[]", {}, 400),
        ("/api/check", b'{"answer": 3}', {}, 400),
        ("/api/entity?id=nope", None, {}, 404),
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
    assert [doc_id for doc_id, _ in find_documents([str(tmp_path)])] == ["a.md"]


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
