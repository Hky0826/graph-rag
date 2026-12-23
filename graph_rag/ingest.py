"""Splits documents into passages and pulls names and relations out of them."""
from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape

from graph_rag.text import HTML_TAG, prose, split_sentences, strip_markup

CO_OCCURS = "appears with"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    line: int = 1
    title: str = ""


@dataclass
class Triple:
    subject: str
    relation: str
    obj: str
    chunk_id: str


_WORD = r"[A-Z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*"
_NAME = rf"{_WORD}(?:[ \t]+{_WORD}){{0,2}}"

_VERBS = {
    "use": r"uses|leverages|implements|employs|applies|wraps|extends|supports|provides|integrates with",
    "affect": r"causes|triggers|leads to|produces|prevents|mitigates|reduces|protects|replaces",
    "depend": r"connects to|depends on|requires|calls|routes to|stores in|runs on|is built on|"
    r"is based on|backs|writes to|reads from",
    "is": r"is an|is a|is the|is|are",
}
RELATION_KIND = {verb: kind for kind, verbs in _VERBS.items() for verb in verbs.split("|")}
_RELATIONS = [
    re.compile(
        rf"\b({_NAME})[ \t]+(?:also[ \t]+)?({verbs})\b[ \t]+(?:(?:a|an|the)[ \t]+)?({_NAME})\b"
        # "Flask is a WSGI framework" must not become "Flask is a WSGI".
        + (r"(?=\s*(?:[.,;:)]|$))" if kind == "is" else "")
    )
    for kind, verbs in _VERBS.items()
]
_VERB_FOLLOWS = re.compile(rf"[ \t]+(?:{'|'.join(_VERBS.values())})\b")

# Capitalized words that open sentences or headings but do not name anything.
_NOT_NAMES = frozenset(
    """a added after all also although an and false none true another any are as at be because before both
    but by can changed consider default do does each either every example first for from given has have he
    here how however i if in into is it its last let like many may more most must new next no not
    note now of on once one only optional or other our over page removed result results return returns see
    set she should since so some such than that the their them then there these they this those
    through to two under unless until up use used using we what when where whether which while who
    why will with without yes you your
    add allow allowed assign build calling change check choose configure configuring create define delete
    deploy deploying disable enable ensure fix fixed generate get getting import include install make
    managing prevented raises read refactor remove replace requires run running start therefore tweak
    unlike update upgrade uses write""".split()
)

_RULE = re.compile(r"([=\-~^*+#\"'.])\1{2,}")
_LIST_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s")
_CODE_DIRECTIVE = re.compile(r"\.\. (?:code-block|sourcecode|code)::")
_VERSION_DIRECTIVES = {
    "versionadded": "New in version",
    "versionchanged": "Changed in version",
    "deprecated": "Deprecated since version",
}
_SKIPPED_DIRECTIVE = re.compile(
    r"\.\. (?:toctree|image|figure|module|currentmodule|auto\w+|include|index|_[^:]*:|\|)"
)
_MYST_DIRECTIVE = re.compile(r"(?:`{3,}|~{3,})\{([\w:-]+)\}\s*(.*)")  # Sphinx in Markdown
_CODE_NAMES = {"code-block", "sourcecode", "code", "code-cell", "eval-rst"}
_SKIPPED_NAMES = {"toctree", "image", "figure", "include", "contents", "currentmodule", "module"}
_RST_SIGNS = re.compile(r"^\.\. [\w-]+::|:[a-z-]+:`|^\.\. _[^:]+:|\w``", re.MULTILINE)
_BOX_MARKER = re.compile(r"(?:!!!|\?\?\?\+?|///|:::)\s*[\w-]*\s*(.*)")  # MkDocs and Docusaurus notes


@dataclass
class _Block:
    text: str
    line: int
    section: str
    is_code: bool = False


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def is_rst(doc_id: str, text: str) -> bool:
    """Whether to read a file as reStructuredText. Some projects, like Django, keep it in .txt."""
    name = doc_id.lower()
    if name.endswith(".rst"):
        return True
    return name.endswith(".txt") and len(_RST_SIGNS.findall(text)) >= 3


def _front_matter(lines: list[str]) -> tuple[int, str]:
    """The number of lines of YAML at the top of a Markdown file, and the title they set."""
    if not lines or lines[0].strip() != "---":
        return 0, ""
    for number, line in enumerate(lines[1:80], 1):
        if line.strip() == "---":
            titles = (re.match(r"title:\s*(.+)", x) for x in lines[1:number])
            title = next((t.group(1).strip().strip("\"'") for t in titles if t), "")
            return number + 1, title
    return 0, ""


def _blocks(text: str, rst: bool) -> tuple[list[_Block], str]:
    """Reads a document into paragraphs and code blocks. Returns them with the document title."""
    if not rst:
        text = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)
    lines = text.expandtabs(4).splitlines()
    blocks: list[_Block] = []
    paragraph: list[str] = []
    start = 0
    i, title = _front_matter(lines)
    section = title

    def end_paragraph() -> None:
        if paragraph:
            cleaned = strip_markup("\n".join(paragraph))
            if cleaned:
                blocks.append(_Block(cleaned, start + 1, section))
            paragraph.clear()

    def add_code(body: list[str], line: int) -> None:
        while body and not body[0].strip():
            body.pop(0)
            line += 1
        while body and not body[-1].strip():
            body.pop()
        if body:
            margin = min(_indent(b) for b in body if b.strip())
            code = "\n".join(b[margin:].rstrip() for b in body)
            if "<font" in code or "<span" in code:  # colored terminal output
                code = unescape(HTML_TAG.sub("", code))
            blocks.append(_Block(code, line, section, True))

    def indented_after(index: int, margin: int) -> int:
        """Index of the first line after `index` that is not blank and not indented past margin."""
        while index < len(lines) and (not lines[index].strip() or _indent(lines[index]) > margin):
            index += 1
        return index

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        fence = re.match(r"(`{3,}|~{3,})", line)
        if fence and not rst:
            end_paragraph()
            close = i + 1
            while close < len(lines) and not lines[close].strip().startswith(fence.group(1)):
                close += 1
            body = i + 1
            directive = _MYST_DIRECTIVE.match(line)
            if directive:
                while body < close and re.match(r"\s*:[\w-]+:", lines[body]):
                    body += 1
            if directive and directive.group(1) not in _CODE_NAMES:
                # A note or similar: keep its title, then read what is inside as usual.
                if directive.group(2) and directive.group(1) not in _SKIPPED_NAMES:
                    start = i
                    paragraph.append(directive.group(2))
                    end_paragraph()
                lines[close : close + 1] = [""]
                i = close if directive.group(1) in _SKIPPED_NAMES else body
                continue
            add_code(lines[body:close], body + 1)
            i = close + 1
            continue

        if rst and line.startswith(".."):
            end_paragraph()
            end = indented_after(i + 1, _indent(raw))
            if _CODE_DIRECTIVE.match(line):
                body = i + 1
                while body < end and re.match(r"\s*:[\w-]+:", lines[body]):
                    body += 1
                add_code(lines[body:end], body + 1)
                i = end
            elif _SKIPPED_DIRECTIVE.match(line) or "::" not in line:
                i = end
            else:
                # A note or a described function: keep its argument, then read the body as prose.
                name, argument = (part.strip() for part in line[2:].split("::", 1))
                if argument and name in _VERSION_DIRECTIVES:
                    argument = f"{_VERSION_DIRECTIVES[name]} {argument}"
                if argument:
                    start = i
                    paragraph.append(argument)
                    end_paragraph()
                i += 1
            continue
        if rst and re.fullmatch(r":[\w-]+:.*", line) and not paragraph:
            i += 1  # an option of the directive above
            continue
        box = None if rst else _BOX_MARKER.match(line)
        if box:
            end_paragraph()
            if box.group(1):
                start = i
                paragraph.append(box.group(1).strip("\"' |"))
                end_paragraph()
            i += 1
            continue

        if not line:
            end_paragraph()
            i += 1
            continue

        heading = None if rst else re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        underlined = (
            not paragraph
            and not _LIST_ITEM.match(line)
            and not _RULE.fullmatch(line)
            and _RULE.fullmatch(following)
            and len(following) >= len(line)
            and (rst or following[0] in "=-")
        )
        if heading or underlined:
            end_paragraph()
            section = strip_markup(heading.group(1) if heading else line)
            title = title or section
            i += 1 if heading else 2
            continue
        if _RULE.fullmatch(line) or re.fullmatch(r"\|?[\s:|-]+\|?", line):
            end_paragraph()
            i += 1
            continue

        if not paragraph:
            start = i
        if paragraph and not _LIST_ITEM.match(line) and not line.startswith("|"):
            paragraph[-1] += " " + line
        else:
            paragraph.append(line.strip("|").strip() if line.startswith("|") else line)

        if rst and line.endswith("::") and not following:
            paragraph[-1] = paragraph[-1][:-1]
            end_paragraph()
            end = indented_after(i + 1, _indent(raw))
            add_code(lines[i + 1 : end], i + 2)
            i = end
            continue
        i += 1
    end_paragraph()
    return blocks, title


def _pack(units: list[str], limit: int, joiner: str) -> list[str]:
    pieces = [units[0]]
    for unit in units[1:]:
        if len(pieces[-1]) + len(joiner) + len(unit) <= limit:
            pieces[-1] += joiner + unit
        else:
            pieces.append(unit)
    return pieces


def _split_text(text: str, limit: int) -> list[str]:
    """Cuts text that is too long for one passage: at line ends, else sentence ends, else spaces."""
    if len(text) <= limit:
        return [text]
    lines = text.split("\n")
    if len(lines) > 1:
        return _pack([piece for line in lines for piece in _split_text(line, limit)], limit, "\n")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        return _pack([piece for s in sentences for piece in _split_text(s, limit)], limit, " ")
    cut = text.rfind(" ", 1, limit)
    cut = cut if cut > 0 else limit
    return [text[:cut], *_split_text(text[cut:].lstrip(), limit)]


def chunk_document(doc_id: str, text: str, max_chars: int = 700) -> list[Chunk]:
    """Splits a Markdown, reStructuredText or plain text document into passages.

    A passage never crosses a heading. Code keeps its line breaks and is fenced with ``` so that
    readers of the chunk can tell it from prose.
    """
    blocks, title = _blocks(text, rst=is_rst(doc_id, text))
    chunks: list[Chunk] = []
    parts: list[str] = []
    line, section = 1, ""

    def flush() -> None:
        if parts:
            number = len(chunks) + 1
            body = "\n\n".join(parts)
            chunks.append(Chunk(f"{doc_id}#c{number}", doc_id, section, body, line, title))
            parts.clear()

    for block in blocks:
        for piece in _split_text(block.text, max_chars):
            size = sum(len(p) + 2 for p in parts) + len(piece)
            # Keep a list or example with the sentence that introduces it, even if that runs long.
            introduced = parts and parts[-1].endswith(":")
            if block.section != section or size > max_chars * (2 if introduced else 1):
                flush()
            if not parts:
                line, section = block.line, block.section
            parts.append(f"```\n{piece}\n```" if block.is_code else piece)
    flush()
    return chunks


def _trim_name(name: str) -> str:
    parts = name.split()
    while parts and parts[0].lower() in _NOT_NAMES:
        parts.pop(0)
    while parts and parts[-1].lower() in _NOT_NAMES:
        parts.pop()
    trimmed = " ".join(parts)
    return trimmed[:-1] if re.fullmatch(r"[A-Z]{2,}s", trimmed) else trimmed  # URLs -> URL


def extract_entities(text: str) -> list[str]:
    """Finds capitalized names and acronyms of up to three words.

    A plain capitalized word that opens a sentence ("Instead", "Check") only counts if something
    else shows it is a name: it also appears mid-sentence, or a relation verb follows it.
    """
    found: list[tuple[str, bool]] = []
    for sentence in split_sentences(prose(text)):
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


def extract_relations(text: str) -> list[tuple[str, str, str]]:
    """Finds "Name verb Name" statements, such as ("TokenVault", "mitigates", "ReplayStorm")."""
    found: dict[tuple[str, str, str], None] = {}
    for sentence in split_sentences(prose(text)):
        for pattern in _RELATIONS:
            for m in pattern.finditer(sentence):
                subject, obj = _trim_name(m.group(1)), _trim_name(m.group(3))
                if subject and obj and subject.lower() != obj.lower():
                    found.setdefault((subject, m.group(2), obj))
    return list(found)


def extract_triples(chunk: Chunk) -> list[Triple]:
    """The chunk's stated relations, plus a weak link between names that share a paragraph."""
    stated = extract_relations(chunk.text)
    triples = [Triple(s, verb, o, chunk.chunk_id) for s, verb, o in stated]
    linked = {frozenset((s.lower(), o.lower())) for s, _, o in stated}
    for paragraph in prose(chunk.text).split("\n\n"):
        names = extract_entities(paragraph)
        for i, first in enumerate(names):
            for second in names[i + 1 : i + 4]:
                pair = frozenset((first.lower(), second.lower()))
                if len(pair) == 2 and pair not in linked:
                    linked.add(pair)
                    triples.append(Triple(first, CO_OCCURS, second, chunk.chunk_id))
    return triples
