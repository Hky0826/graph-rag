"""Finds documents on disk or behind a GitHub link and loads them into a retriever."""
from __future__ import annotations

import time
from pathlib import Path, PurePosixPath

from graph_rag.cache import cache_folder
from graph_rag.github import fetch, is_link
from graph_rag.retriever import HybridGraphRetriever

SUFFIXES = {".md", ".mdx", ".markdown", ".txt", ".rst"}
SKIP_DIRS = {"node_modules", "venv", "__pycache__", "dist", "build"}


def locate(paths: list[str]) -> list[tuple[str, Path]]:
    """Returns (name, path) pairs, downloading what is behind GitHub links."""
    return [fetch(p, SUFFIXES, cache_folder()) if is_link(p) else (Path(p).as_posix(), Path(p)) for p in paths]


def find_documents(roots: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    """Returns (doc_id, path) pairs. Folders are searched recursively, skipping hidden ones.

    Ids are relative to the folder if there is just one, and start with its name otherwise.
    """
    found: dict[Path, tuple[str, Path]] = {}
    for name, root in roots:
        if root.is_file():
            found.setdefault(root.resolve(), (name, root))
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                inside = path.relative_to(root)
                if any(p.startswith(".") or p in SKIP_DIRS for p in inside.parts):
                    continue
                if path.is_file() and path.suffix.lower() in SUFFIXES:
                    doc_id = (inside if len(roots) == 1 else PurePosixPath(name) / inside).as_posix()
                    found.setdefault(path.resolve(), (doc_id, path))
        else:
            raise FileNotFoundError(f"no such file or directory: {root}")
    return list(found.values())


class Library:
    """Keeps a retriever in step with files on disk."""

    def __init__(self, retriever: HybridGraphRetriever, paths: list[str]) -> None:
        self.retriever = retriever
        self.roots = locate(paths)
        self._seen: dict[str, tuple[int, int]] = {}
        self._checked = 0.0
        self.version = 0  # goes up whenever the documents change

    def __len__(self) -> int:
        return len(self._seen)

    def refresh(self, every: float = 0) -> bool:
        """Indexes new and changed files and drops deleted ones. Returns whether anything changed.

        With `every`, does nothing if the last look at the disk was less than that many seconds ago.
        """
        if every and time.monotonic() - self._checked < every:
            return False
        found = {}
        for doc_id, path in find_documents(self.roots):
            try:
                stat = path.stat()
                found[doc_id] = (stat.st_mtime_ns, stat.st_size)
                if self._seen.get(doc_id) != found[doc_id]:
                    self.retriever.index_document(doc_id, path.read_text(encoding="utf-8", errors="replace"))
            except FileNotFoundError:  # deleted while we were looking
                found.pop(doc_id, None)
        gone = self._seen.keys() - found.keys()
        for doc_id in gone:
            self.retriever.remove_document(doc_id)
        changed = found != self._seen
        self.version += changed
        self._seen = found
        self._checked = time.monotonic()
        return changed
