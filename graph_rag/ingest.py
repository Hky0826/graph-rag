from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str


@dataclass
class Triple:
    subject: str
    relation: str
    obj: str
    chunk_id: str


_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,2})\s+"
            r"(uses|leverages|implements|employs|applies)\s+"
            r"([A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,2})\b"
        ),
        "USES",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,2})\s+"
            r"(causes|triggers|leads to|produces|prevents|mitigates|reduces|protects)\s+"
            r"([A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,2})\b"
        ),
        "AFFECTS",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,2})\s+"
            r"(connects to|depends on|calls|routes to|stores in|runs on|backs)\s+"
            r"([A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,2})\b"
        ),
        "DEPENDS_ON",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,2})\s+"
            r"(is|are)\s+(?:a|an|the)?\s*"
            r"([A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,2})\b"
        ),
        "IS_A",
    ),
]


def chunk_document(doc_id: str, text: str, max_chars: int = 420) -> list[Chunk]:
    """Layout-aware markdown/paragraph chunker preserving section headers."""
    chunks: list[Chunk] = []
    current_section = "root"
    buffer: list[str] = []
    idx = 0

    def flush() -> None:
        nonlocal idx
        joined = " ".join(buffer).strip()
        if joined:
            idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#c{idx}",
                    doc_id=doc_id,
                    section=current_section,
                    text=joined,
                )
            )
        buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith("#"):
            flush()
            current_section = stripped.lstrip("#").strip() or "root"
            continue
        if sum(len(x) for x in buffer) + len(stripped) > max_chars:
            flush()
        buffer.append(stripped)
    flush()
    return chunks


def extract_entities(text: str) -> list[str]:
    """Extracts capitalized multi-word technical entities and acronyms."""
    raw = re.findall(
        r"\b(?:[A-Z][A-Za-z0-9_-]{1,}(?:\s+[A-Z][A-Za-z0-9_-]{1,}){0,2})\b",
        text,
    )
    stop = {"The", "This", "That", "These", "When", "Where", "While", "For", "In", "On", "At", "To", "It"}
    seen: list[str] = []
    for item in raw:
        clean = item.strip()
        if clean in stop or len(clean) < 2:
            continue
        if clean not in seen:
            seen.append(clean)
    return seen


def extract_triples(chunk: Chunk) -> list[Triple]:
    """Extracts typed (subject, relation, object) triples + co-occurrence links from a chunk."""
    triples: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()

    for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
        for pattern, rel_type in _RELATION_PATTERNS:
            for m in pattern.finditer(sent):
                subj = m.group(1).strip()
                verb = m.group(2).strip().upper().replace(" ", "_")
                obj = m.group(3).strip()
                if subj.lower() == obj.lower():
                    continue
                rel = f"{rel_type}:{verb}"
                key = (subj, rel, obj)
                if key not in seen:
                    seen.add(key)
                    triples.append(Triple(subj, rel, obj, chunk.chunk_id))

    # Add intra-chunk co-occurrence links between extracted entities for multi-hop recall
    ents = extract_entities(chunk.text)
    for i in range(len(ents)):
        for j in range(i + 1, min(len(ents), i + 4)):
            key = (ents[i], "CO_OCCURS", ents[j])
            if key not in seen and ents[i] != ents[j]:
                seen.add(key)
                triples.append(Triple(ents[i], "CO_OCCURS", ents[j], chunk.chunk_id))

    return triples
