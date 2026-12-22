"""Loads text and markdown files from disk into a retriever."""
from __future__ import annotations

from pathlib import Path

from graph_rag.retriever import HybridGraphRetriever

SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
SKIP_DIRS = {"node_modules", "venv", "__pycache__", "dist", "build"}


def find_documents(paths: list[str]) -> list[tuple[str, Path]]:
    """Returns (doc_id, path) pairs. Folders are searched recursively, skipping hidden ones.

    Ids are relative to the folder if there is just one, and the paths as given otherwise.
    """
    found: dict[Path, tuple[str, Path]] = {}
    for raw in paths:
        root = Path(raw)
        if root.is_file():
            found.setdefault(root.resolve(), (root.as_posix(), root))
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                inside = path.relative_to(root)
                if any(p.startswith(".") or p in SKIP_DIRS for p in inside.parts):
                    continue
                if path.is_file() and path.suffix.lower() in SUFFIXES:
                    doc_id = (inside if len(paths) == 1 else path).as_posix()
                    found.setdefault(path.resolve(), (doc_id, path))
        else:
            raise FileNotFoundError(f"no such file or directory: {raw}")
    return list(found.values())


def load_paths(retriever: HybridGraphRetriever, paths: list[str]) -> int:
    """Indexes every document under `paths` and returns how many there were."""
    documents = find_documents(paths)
    for doc_id, path in documents:
        retriever.index_document(doc_id, path.read_text(encoding="utf-8", errors="replace"))
    return len(documents)
