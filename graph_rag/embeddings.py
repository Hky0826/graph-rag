"""Vectors from any server with an OpenAI-style /embeddings endpoint, such as Ollama."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from array import array
from pathlib import Path
from typing import Sequence

BATCH = 64


def _cache_path() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(root) / "graph-rag" / "vectors.db"


class EmbeddingServer:
    """Embeds texts over HTTP and remembers the vectors on disk, so a restart does not redo them.

    `url` is the base URL, for example http://localhost:11434/v1 for Ollama. A key, if the server
    needs one, comes from the GRAPH_RAG_API_KEY environment variable.
    """

    def __init__(self, url: str, model: str, cache: Path | None = None) -> None:
        self.url = url.rstrip("/") + "/embeddings"
        self.model = model
        self._cache = cache or _cache_path()

    def _open_cache(self) -> sqlite3.Connection:
        self._cache.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._cache)
        db.execute("create table if not exists vectors (key blob primary key, vector blob)")
        return db

    def _key(self, text: str) -> bytes:
        return hashlib.sha256("\0".join((self.url, self.model, text)).encode()).digest()

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("GRAPH_RAG_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps({"model": self.model, "input": list(texts)}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url, body, headers), timeout=300) as response:
                items = json.load(response)["data"]
        except urllib.error.HTTPError as error:
            detail = error.read(300).decode("utf-8", "replace").strip()
            raise ConnectionError(f"{self.url} answered {error.code}: {detail}") from error
        except (OSError, ValueError, KeyError) as error:
            raise ConnectionError(f"could not get embeddings from {self.url}: {error}") from error
        if len(items) != len(texts):
            raise ConnectionError(f"{self.url} returned {len(items)} vectors for {len(texts)} texts")
        return [item["embedding"] for item in sorted(items, key=lambda item: item["index"])]

    def __call__(self, texts: Sequence[str]) -> list[Sequence[float]]:
        found: list[Sequence[float] | None] = [None] * len(texts)
        db = self._open_cache()
        try:
            keys = [self._key(text) for text in texts]
            for i, key in enumerate(keys):
                row = db.execute("select vector from vectors where key = ?", (key,)).fetchone()
                if row:
                    found[i] = array("f", row[0])
            missing = [i for i, vector in enumerate(found) if vector is None]
            for start in range(0, len(missing), BATCH):
                batch = missing[start : start + BATCH]
                if len(missing) > BATCH:
                    print(f"\rEmbedding {start + len(batch)} of {len(missing)} passages", end="", file=sys.stderr)
                for i, vector in zip(batch, self._request([texts[i] for i in batch]), strict=True):
                    found[i] = kept = array("f", vector)
                    if len(texts) > 1:  # queries are not worth keeping
                        db.execute("insert or replace into vectors values (?, ?)", (keys[i], kept.tobytes()))
                db.commit()
            if len(missing) > BATCH:
                print(file=sys.stderr)
        finally:
            db.close()
        return found  # type: ignore[return-value]
