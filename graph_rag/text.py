"""Tokenizing and light cleanup shared by the index, the graph and the claim check."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how i if in is it its my of on or our that the
    their them these they this those to was we what when where which who why will with you your""".split()
)

_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCED = re.compile(r"^```.*?^```$", re.MULTILINE | re.DOTALL)
_HTML_TAG = re.compile(
    r"</?(?:a|b|br|center|code|details|div|em|h[1-6]|i|img|kbd|li|ol|p|picture|source|span|strong"
    r"|sub|summary|sup|table|tbody|td|th|thead|tr|ul)\b[^>]*>",
    re.IGNORECASE,
)


def stem(word: str) -> str:
    """Folds simple English plurals. Anything smarter tends to mangle identifiers."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())]


def tokenize(text: str) -> list[str]:
    """Search terms: lowercased, plurals folded, stopwords and single characters dropped."""
    return [
        stem(w)
        for w in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())
        if len(w) > 1 and w not in STOPWORDS
    ]


def prose(text: str) -> str:
    """The text without its fenced code blocks."""
    return _FENCED.sub("", text)


def split_sentences(text: str) -> list[str]:
    lines = (_LIST_MARKER.sub("", line) for line in text.splitlines())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", "\n".join(lines)) if s.strip()]


def strip_markup(text: str) -> str:
    """Drops inline Markdown, reStructuredText and HTML syntax, keeping the words."""
    text = re.sub(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])", "", text)
    text = re.sub(r"\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = re.sub(r":[a-z:]+:`[~!]?([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^>]*>`__?", r"\1", text)
    text = re.sub(r"`([^`]+)`__?", r"\1", text)
    text = re.sub(r"(?<=[A-Za-z0-9])__?(?![A-Za-z0-9_])", "", text)
    text = re.sub(r"\*\*|__(?=\S)|`", "", text)
    text = re.sub(r"(?<![\w*])\*(\S(?:[^*\n]*\S)?)\*(?![\w*])", r"\1", text)
    return text.strip()
