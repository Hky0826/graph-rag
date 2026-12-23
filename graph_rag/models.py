"""Clients for models behind an OpenAI-style API, such as the one Ollama serves.

An API key, if the server needs one, comes from the GRAPH_RAG_API_KEY environment variable.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from array import array
from pathlib import Path
from typing import Any, Sequence

from graph_rag.cache import cache_folder

BATCH = 64


def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("GRAPH_RAG_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(300).decode("utf-8", "replace").strip()
        raise ConnectionError(f"{url} answered {error.code}: {detail}") from error
    except (OSError, ValueError) as error:
        raise ConnectionError(f"no answer from {url}: {error}") from error


class EmbeddingServer:
    """Embeds texts and remembers the vectors on disk, so a restart does not redo them.

    `url` is the base URL, for example http://localhost:11434/v1 for Ollama.
    """

    def __init__(self, url: str, model: str, cache: Path | None = None) -> None:
        self.url = url.rstrip("/") + "/embeddings"
        self.model = model
        self._cache = cache or cache_folder() / "vectors.db"

    def _open_cache(self) -> sqlite3.Connection:
        self._cache.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._cache)
        db.execute("create table if not exists vectors (key blob primary key, vector blob)")
        return db

    def _key(self, text: str) -> bytes:
        return hashlib.sha256("\0".join((self.url, self.model, text)).encode()).digest()

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        items = _post(self.url, {"model": self.model, "input": list(texts)}).get("data", [])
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


_QUESTION = """Here are excerpts from the documentation.

{sources}

Claim: {claim}

Going only by these excerpts, is the claim correct? Answer with one word:
yes - the excerpts say this, in these or other words
no - the excerpts say something else
unknown - the excerpts do not say
"""


class Judge:
    """Asks a chat model whether some passages say what a claim says."""

    def __init__(self, url: str, model: str) -> None:
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model

    def __call__(self, claim: str, passages: Sequence[str]) -> str:
        """Returns "yes", "no" or "unknown"."""
        prompt = _QUESTION.format(sources="\n\n---\n\n".join(passages), claim=claim)
        reply = _post(
            self.url,
            {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
        )
        try:
            text = reply["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise ConnectionError(f"{self.url} sent a reply without an answer") from error
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        answer = re.search(r"\b(yes|no|unknown)\b", text.lower())
        return answer.group(1) if answer else "unknown"
