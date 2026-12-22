from __future__ import annotations

import re
from dataclasses import dataclass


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


_WORD = r"[A-Z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*"
_NAME = rf"{_WORD}(?:[ \t]+{_WORD}){{0,2}}"
_UNDERLINE = re.compile(r"([=\-~^*+#])\1{2,}")

_VERBS: list[tuple[str, str]] = [
    ("USES", r"uses|leverages|implements|employs|applies"),
    ("AFFECTS", r"causes|triggers|leads to|produces|prevents|mitigates|reduces|protects"),
    ("DEPENDS_ON", r"connects to|depends on|calls|routes to|stores in|runs on|backs|writes to|reads from"),
    ("IS_A", r"is an|is a|is the|is|are"),
]
_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"\b({_NAME})[ \t]+({verbs})\b[ \t]+(?:(?:a|an|the)[ \t]+)?({_NAME})\b"), rel)
    for rel, verbs in _VERBS
]

_VERB_FOLLOWS = re.compile(rf"[ \t]+(?:{'|'.join(verbs for _, verbs in _VERBS)})\b")

# Capitalized words that open sentences or headings but do not name anything.
_STOP_ENTITIES = frozenset(
    """a after all also although an and another any are as at be because before both but by can
    consider default do does each either every example first for from given has have he here how
    however if in into is it its last let like many may more most must new next no not note now of
    on once one only optional or other our over page result results return returns see set she
    should since so some such than that the their them then there these they this those through
    to two under unless until up use used using we what when where whether which while who why
    will with without yes you your""".split()
)


def clean_markdown(line: str) -> str:
    """Removes inline markdown and reStructuredText syntax so that it does not hide entity names."""
    line = re.sub(r":[a-z:]+:`~?([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", line)
    line = re.sub(r"`([^`<]+?)\s*<[^>]*>`__?", r"\1", line)
    line = re.sub(r"`([^`]+)`__?|(?<=[A-Za-z0-9])__?(?![A-Za-z0-9_])", r"\1", line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
    return re.sub(r"\*\*|__(?=\S)|(?<=\S)__|`", "", line).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _wrap(line: str, max_chars: int) -> list[str]:
    """Splits an over-long line on sentence boundaries, then on spaces."""
    if len(line) <= max_chars:
        return [line]
    pieces: list[str] = []
    for sentence in split_sentences(line):
        current = ""
        for word in sentence.split():
            if current and len(current) + len(word) + 1 > max_chars:
                pieces.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        pieces.append(current)
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


def chunk_document(doc_id: str, text: str, max_chars: int = 420) -> list[Chunk]:
    """Markdown-aware chunker: splits on headings and blank lines, keeps the section title.

    List items and table rows stay on their own lines so that two unrelated items are never
    read as one sentence. Fenced code blocks are skipped.
    """
    chunks: list[Chunk] = []
    section = "root"
    buffer = ""
    in_fence = False

    def flush() -> None:
        nonlocal buffer
        if buffer:
            chunks.append(Chunk(f"{doc_id}#c{len(chunks) + 1}", doc_id, section, buffer))
        buffer = ""

    lines = text.splitlines()
    for number, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith(("```", "~~~")):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not stripped or stripped.startswith(".. ") or _UNDERLINE.fullmatch(stripped):
            flush()
            continue
        following = lines[number + 1].strip() if number + 1 < len(lines) else ""
        if _UNDERLINE.fullmatch(following) and len(following) >= len(stripped):
            flush()
            section = clean_markdown(stripped)
            continue
        if re.match(r"#{1,6}(\s|$)", stripped):
            flush()
            section = clean_markdown(stripped.lstrip("#")) or "root"
            continue
        is_block = bool(re.match(r"([-*+]\s|\d+\.\s|\|)", stripped))
        line = clean_markdown(re.sub(r"^([-*+]|\d+\.)\s+", "", stripped))
        for piece in _wrap(line, max_chars):
            if buffer and len(buffer) + len(piece) + 1 > max_chars:
                flush()
            if buffer:
                buffer += ("\n" if is_block else " ") + piece
            else:
                buffer = piece
    flush()
    return chunks


def _trim_name(name: str) -> str:
    words = name.split()
    while words and words[0].lower() in _STOP_ENTITIES:
        words.pop(0)
    while words and words[-1].lower() in _STOP_ENTITIES:
        words.pop()
    return " ".join(words)


def extract_entities(text: str) -> list[str]:
    """Extracts capitalized names and acronyms (up to three words).

    A plain capitalized word that opens a sentence ("Instead", "Check") is only kept when
    something else shows it is a name: it also appears mid-sentence, or a relation verb follows.
    """
    found: list[tuple[str, bool]] = []
    for sentence in split_sentences(text):
        for m in re.finditer(rf"\b{_NAME}\b", sentence):
            name = _trim_name(m.group(0))
            if len(name) < 2:
                continue
            doubtful = (
                m.start() == 0
                and name == m.group(0)
                and re.fullmatch(r"[A-Z][a-z]+", name) is not None
                and not _VERB_FOLLOWS.match(sentence, m.end())
            )
            found.append((name, doubtful))
    confirmed = {name for name, doubtful in found if not doubtful}
    return list(dict.fromkeys(name for name, _ in found if name in confirmed))


def extract_triples(chunk: Chunk) -> list[Triple]:
    """Extracts (subject, relation, object) triples plus co-occurrence links from a chunk.

    This is pattern matching, not a language model: it finds `Name verb Name` statements.
    """
    triples: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    linked: set[frozenset[str]] = set()

    def add(subject: str, relation: str, obj: str) -> None:
        key = (subject, relation, obj)
        if subject.lower() != obj.lower() and key not in seen:
            seen.add(key)
            linked.add(frozenset((subject.lower(), obj.lower())))
            triples.append(Triple(subject, relation, obj, chunk.chunk_id))

    for sentence in split_sentences(chunk.text):
        for pattern, rel_type in _RELATION_PATTERNS:
            for m in pattern.finditer(sentence):
                subject, obj = _trim_name(m.group(1)), _trim_name(m.group(3))
                if subject and obj:
                    add(subject, f"{rel_type}:{m.group(2).upper().replace(' ', '_')}", obj)

    entities = extract_entities(chunk.text)
    for i, first in enumerate(entities):
        for second in entities[i + 1 : i + 4]:
            if frozenset((first.lower(), second.lower())) not in linked:
                add(first, "CO_OCCURS", second)

    return triples
