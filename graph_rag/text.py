"""Tokenizing and light cleanup shared by the index, the graph and the claim check."""
from __future__ import annotations

import re
from os.path import commonprefix

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how i if in is it its my of on or our that the
    their them these they this those to was we what when where which who why will with you your""".split()
)

_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCED = re.compile(r"^```.*?^```$", re.MULTILINE | re.DOTALL)
HTML_TAG = re.compile(
    r"</?(?:a|b|br|center|code|details|div|em|font|h[1-6]|i|img|kbd|li|ol|p|picture|source|span|strong"
    r"|sub|summary|sup|table|tbody|td|th|thead|tr|u|ul)\b[^>]*>",
    re.IGNORECASE,
)
_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)  # Hugo


def stem(word: str) -> str:
    """Folds simple English plurals. Used for names, where real stemming would merge too much."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())]


def tokenize(text: str) -> list[str]:
    """The words that matter: lowercased, plurals folded, no stopwords or single characters."""
    return [
        stem(w)
        for w in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())
        if len(w) > 1 and w not in STOPWORDS
    ]


def appears_in(word: str, words: set[str]) -> bool:
    """Whether the word, or a close form of it such as "scheduling" for "schedule", is in the set."""
    if word in words:
        return True
    if len(word) < 5:
        return False
    alike = (w for w in words if w[:4] == word[:4])
    return any(len(commonprefix([word, w])) >= 0.65 * max(len(word), len(w)) for w in alike)


def ngrams(text: str, size: int = 4) -> list[str]:
    """Overlapping pieces of each word: "nodes" gives _nod, node, odes, des_.

    Searching these instead of whole words lets "scheduling" find "schedule" and forgives most
    typos, without a stemmer.
    """
    pieces = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word not in STOPWORDS:
            padded = f"_{word}_"
            pieces += [padded[i : i + size] for i in range(max(1, len(padded) - size + 1))]
    return pieces


def prose(text: str) -> str:
    """The text without its fenced code blocks."""
    return _FENCED.sub("", text)


def split_sentences(text: str) -> list[str]:
    lines = (_LIST_MARKER.sub("", line) for line in text.splitlines())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", "\n".join(lines)) if s.strip()]


def _shortcode_text(match: re.Match[str]) -> str:
    """Hugo shortcodes mostly render boxes and versions. A few carry words of the sentence."""
    code = match.group(0)
    words_in_it = re.search(r'\btext="([^"]*)"', code) or re.search(r'heading "([^"]*)"', code)
    return words_in_it.group(1) if words_in_it else ""


def strip_markup(text: str) -> str:
    """Drops inline Markdown, reStructuredText and HTML syntax, keeping the words."""
    text = _SHORTCODE.sub(_shortcode_text, text)
    text = re.sub(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])", "", text)
    text = re.sub(r"\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", text)
    text = HTML_TAG.sub("", text)
    text = re.sub(r"\{[\w:-]+\}(?=`)", "", text)  # roles in MyST Markdown
    text = re.sub(r":[a-z:-]+:`[~!]?([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^>]*>`__?", r"\1", text)
    text = re.sub(r"`([^`]+)`__?", r"\1", text)
    text = re.sub(r"(?<![\w_])_([^_\n]+)_(?![\w_])", r"\1", text)
    text = re.sub(r"(?<=[A-Za-z0-9])__?(?![A-Za-z0-9_])", "", text)
    text = re.sub(r"\*\*|__(?=\S)|`", "", text)
    text = re.sub(r"(?<![\w*])\*(\S(?:[^*\n]*\S)?)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?<=\w)\\s\b", "s", text)  # rst writes the plural of a role as `X`\s
    return text.strip()
