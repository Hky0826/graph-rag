import json
import threading
import urllib.error
import urllib.request

import pytest

from graph_rag.cli import build_demo_retriever, main
from graph_rag.loader import find_documents
from graph_rag.server import create_server


def test_folder_loading_skips_hidden_and_unrelated_files(tmp_path) -> None:
    (tmp_path / "a.md").write_text("Alpha uses Beta.")
    (tmp_path / "b.py").write_text("x = 1")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.md").write_text("Hidden.")
    assert [p.name for _, p in find_documents([str(tmp_path), str(tmp_path / "a.md")])] == ["a.md"]


def test_query_and_verify_commands(tmp_path, capsys) -> None:
    (tmp_path / "a.md").write_text("Alpha uses Beta for caching.")
    assert main(["query", "What does Alpha use?", str(tmp_path), "--json"]) == 0
    assert "Beta" in json.loads(capsys.readouterr().out)["hits"][0]["text"]
    assert main(["verify", "Alpha caching", "Alpha uses Gamma for caching.", str(tmp_path)]) == 1


def test_missing_path_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["query", "x", "does-not-exist"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "body,content_type,status",
    [
        (b"not json", "application/json", 400),
        (b"[]", "application/json", 400),
        (b'{"query": "x", "top_k": "many"}', "application/json", 400),
        (b'{"query": "x"}', "text/plain", 415),
    ],
)
def test_server_rejects_bad_requests(body: bytes, content_type: str, status: int) -> None:
    srv = create_server(build_demo_retriever(), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_address[1]}/api/query",
            data=body,
            headers={"Content-Type": content_type},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request)
        assert exc.value.code == status
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_rejects_foreign_host_header() -> None:
    srv = create_server(build_demo_retriever(), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/graph"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(urllib.request.Request(url, headers={"Host": "evil.example"}))
        assert exc.value.code == 403
        assert urllib.request.urlopen(url).status == 200
    finally:
        srv.shutdown()
        srv.server_close()
