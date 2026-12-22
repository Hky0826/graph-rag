"""Loads text and markdown files from disk into a retriever."""
from __future__ import annotations

from pathlib import Path

from graph_rag.retriever import HybridGraphRetriever

SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
SKIP_DIRS = {"node_modules", "venv", "__pycache__", "dist", "build"}


def find_documents(paths: list[str]) -> list[tuple[str, Path]]:
    """Returns (doc_id, path) pairs. Directories are searched recursively, skipping hidden ones."""
    found: dict[Path, str] = {}
    for raw in paths:
        root = Path(raw)
        if root.is_file():
            found.setdefault(root.resolve(), root.as_posix())
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                parts = path.relative_to(root).parts
                if any(p.startswith(".") or p in SKIP_DIRS for p in parts):
                    continue
                if path.is_file() and path.suffix.lower() in SUFFIXES:
                    found.setdefault(path.resolve(), path.as_posix())
        else:
            raise FileNotFoundError(f"no such file or directory: {raw}")
    return [(doc_id, path) for path, doc_id in found.items()]


def load_paths(retriever: HybridGraphRetriever, paths: list[str]) -> int:
    """Indexes every document under `paths` and returns how many were indexed."""
    documents = find_documents(paths)
    for doc_id, path in documents:
        retriever.index_document(doc_id, path.read_text(encoding="utf-8", errors="replace"))
    return len(documents)
