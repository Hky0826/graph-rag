"""Checks an answer, sentence by sentence, against the text it should be based on.

On its own this compares words, not meaning. It catches citations that point to nothing, numbers
and names that the evidence does not contain, flipped negations and reversed relations. It does not
understand paraphrase, so treat "unsupported" as "go and look", not as "false".

With a judge, a language model reads the passages and decides instead. See `models.Judge`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import islice
from typing import Callable, Sequence

from graph_rag.ingest import RELATION_KIND, Chunk, extract_entities, extract_relations
from graph_rag.retriever import HybridGraphRetriever, RetrievalHit
from graph_rag.text import appears_in, prose, split_sentences, strip_markup, tokenize

SUPPORTED, WEAK, UNSUPPORTED = "SUPPORTED", "WEAKLY_SUPPORTED", "UNSUPPORTED"
SUPPORTED_FROM, WEAK_FROM = 0.6, 0.3

_CITATION = re.compile(r"\[chunk:\s*([^\]]+?)\s*\]")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%)?")
_NEGATION = re.compile(r"\b(?:not|no|never|none|cannot|without|neither|nor)\b|n't\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[,;:.()]|\b(?:and|but|or|because|if|unless|until|when|while|so)\b", re.IGNORECASE)

# Words that carry the sentence rather than the claim. Whether the source has them says nothing.
_FILLER = frozenset(
    """across actually already also always another anyone around because become both bring call come do done each
    effectively either else entire even every everyone exactly existing find follow get give go goe going has
    have having it just keep kind let like longer look make many mean most much need new no not of off on
    only other out over own pick provide put recent rely same see several should show simply so some still such
    take than them then there through too turn turned up use used using very want way well whatever
    whichever while whole within without would yet you""".split()
)

_OPPOSITES = [
    ({"enable", "enabled"}, {"disable", "disabled"}),
    ({"allow", "let", "permit"}, {"prevent", "protect", "deny", "forbid", "block", "stop"}),
    ({"before"}, {"after"}),
    ({"always"}, {"never", "sometime"}),
    ({"minimum", "least"}, {"maximum", "most"}),
    ({"keep", "retain"}, {"delete", "deleted", "remove", "discard"}),
    ({"include", "included"}, {"exclude", "excluded"}),
    ({"public"}, {"private"}),
    ({"optional"}, {"required", "mandatory"}),
    ({"increase"}, {"decrease", "reduce"}),
    ({"first"}, {"last"}),
]


@dataclass
class ClaimVerdict:
    sentence: str
    status: str
    support_score: float
    cited_chunks: list[str]
    best_evidence_chunk: str | None
    missing_numbers: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class GroundingReport:
    claims: list[ClaimVerdict]

    def _count(self, status: str) -> int:
        return sum(c.status == status for c in self.claims)

    @property
    def grounding_score(self) -> float:
        """Share of supported claims, with weakly supported ones counted half."""
        return (self._count(SUPPORTED) + 0.5 * self._count(WEAK)) / max(1, len(self.claims))

    @property
    def has_unsupported(self) -> bool:
        return self._count(UNSUPPORTED) > 0


def _numbers(text: str) -> set[str]:
    found = set()
    for digits, percent in _NUMBER.findall(text):
        value = digits.replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        found.add(value + ("%" if percent else ""))
    return found


def _relations(text: str) -> set[tuple[str, str, str]]:
    return {
        (s.lower(), RELATION_KIND[verb], o.lower())
        for s, verb, o in extract_relations(text)
        if RELATION_KIND[verb] != "is"
    }


def _negated(text: str) -> set[str]:
    """The word each "not" applies to, which is nearly always the next one that means something."""
    clauses = (_CLAUSE_END.split(text[m.end() :], 1)[0] for m in _NEGATION.finditer(text))
    following = ([w for w in tokenize(c) if w == "use" or w not in _FILLER] for c in clauses)
    return {words[0] for words in following if words}


def _contradiction(claim: str, source: str) -> str:
    """What the claim says against a source sentence on the same subject, if anything."""
    said, stated = set(tokenize(claim)), set(tokenize(source))
    for one, other in ((claim, source), (source, claim)):
        present = set(tokenize(other)) - _negated(other)
        if any(appears_in(word, present) for word in _negated(one)):
            return "One of the claim and the source says \"not\", the other does not"
    for left, right in _OPPOSITES:
        for a, b in ((left, right), (right, left)):
            if said & a and stated & b and not said & b and not stated & a:
                return f"The claim says \"{min(said & a)}\", the source \"{min(stated & b)}\""
    return ""


def _list(items: list[str]) -> str:
    return ", ".join(items)


def split_claims(answer: str) -> list[str]:
    """Splits into sentences, keeping a citation written after the full stop with its sentence."""
    lines = [strip_markup(re.sub(r"^\s*#{1,6}\s+", "", line)) for line in answer.splitlines()]
    claims: list[str] = []
    for sentence in split_sentences("\n".join(lines)):
        lead = re.match(rf"(?:{_CITATION.pattern}[\s.,;]*)+", sentence)
        if lead and claims:
            claims[-1] += " " + lead.group(0).strip()
            sentence = sentence[lead.end() :].strip()
        if sentence:
            claims.append(sentence)
    return claims


@dataclass
class _Evidence:
    """A passage, and what a reader of it would also have in view."""

    chunk_id: str
    text: str
    heading: str = ""
    around: str = ""  # the neighbouring passages, which often hold the subject's name


@dataclass
class _Verdict:
    status: str
    score: float
    chunk_id: str | None = None
    numbers: list[str] = field(default_factory=list)
    reason: str = ""


def _absent(items: list[str]) -> str:
    return f"{_list(items)} {'does' if len(items) == 1 else 'do'} not appear in the source"


def _judge(claim: str, passages: list[_Evidence], rarity: Callable[[str], float]) -> _Verdict:
    """Compares one claim with the passages that could support it, and goes by the closest one."""
    if not passages:
        return _Verdict(UNSUPPORTED, 0.0, reason="Nothing in the documents matches this")

    words = list(dict.fromkeys(tokenize(claim)))
    words = [w for w in words if w not in _FILLER] or words
    weight = {word: 0.1 + rarity(word) for word in words}  # "nonce" says more than "use"

    def share(text: str) -> tuple[float, list[str]]:
        """The weighted share of the claim's words that a text has, and the words it lacks."""
        known = set(tokenize(text))
        missing = [word for word in words if not appears_in(word, known)]
        return 1 - sum(weight[w] for w in missing) / sum(weight.values()), missing

    best: tuple | None = None
    for passage in passages:
        in_view = f"{passage.heading}\n\n{passage.around}\n\n{passage.text}"
        known = set(tokenize(in_view))
        numbers = sorted(_numbers(claim) - _numbers(in_view))
        names = [n for n in extract_entities(claim) if not all(appears_in(w, known) for w in tokenize(n))]
        whole, missing = share(passage.text)
        sentences = split_sentences(prose(passage.text)) or [passage.text]
        near, sentence = max(((share(s)[0], s) for s in sentences), key=lambda x: x[0])
        score = (whole + near) / 2
        fit = (not numbers and not names, -len(numbers) - len(names), score)
        if best is None or fit > best[0]:
            best = fit, passage, score, sentence, numbers, names, missing
    _, passage, score, sentence, numbers, names, missing = best

    def reject(reason: str) -> _Verdict:
        return _Verdict(UNSUPPORTED, score * 0.35, passage.chunk_id, numbers, reason)

    if numbers:
        return reject(_absent(numbers))
    if names:
        return reject(_absent(names))

    stated = _relations(passage.text)
    for subject, kind, obj in _relations(claim):
        if (obj, kind, subject) in stated and (subject, kind, obj) not in stated:
            return reject("The source says this the other way round")

    if score >= 0.45 and (reason := _contradiction(claim, sentence)):
        if _NEGATION.search(claim) and _NEGATION.search(sentence):  # each says "not" about something
            return _Verdict(WEAK, score, passage.chunk_id, [], "Compare what is said not to be the case")
        return reject(reason)

    if score >= SUPPORTED_FROM:
        return _Verdict(SUPPORTED, score, passage.chunk_id)
    missing = sorted(missing, key=lambda w: -weight[w])[:4]
    reason = f"The source does not mention: {_list(missing)}"
    return _Verdict(WEAK if score >= WEAK_FROM else UNSUPPORTED, score, passage.chunk_id, [], reason)


# Takes a claim and the passages to hold it against. Returns "yes", "no" or "unknown".
Asker = Callable[[str, Sequence[str]], str]
PASSAGES_TO_READ = 4  # more take longer to read and distract small models


def _ask(judge: Asker, claim: str, passages: list[_Evidence], by_words: _Verdict) -> _Verdict:
    """Lets a language model decide. The comparison of words still says which passage is closest."""
    answer = judge(claim, [f"{p.heading}\n{p.text}" for p in passages[:PASSAGES_TO_READ]])
    if answer == "yes":
        return _Verdict(SUPPORTED, 1.0, by_words.chunk_id)
    reason = "The source says something else" if answer == "no" else "The source does not say this"
    return _Verdict(UNSUPPORTED, 0.0, by_words.chunk_id, by_words.numbers, reason)


def _split_citations(sentence: str) -> tuple[str, list[str]]:
    cited = [c.strip() for group in _CITATION.findall(sentence) for c in group.split(",")]
    return re.sub(r"\s+([.,;!?])", r"\1", _CITATION.sub("", sentence)).strip(), cited


def _check(
    answer: str,
    known: dict[str, _Evidence],
    look_up: Callable[[str], list[_Evidence]],
    rarity: Callable[[str], float],
    judge: Asker | None,
) -> GroundingReport:
    claims = []
    for sentence in split_claims(answer):
        claim, cited = _split_citations(sentence)
        if not tokenize(claim):
            continue
        if missing := [c for c in cited if c not in known]:
            reason = f"Cites {_list(missing)}, which is not among the sources"
            verdict = _Verdict(UNSUPPORTED, 0.0, reason=reason)
        else:
            passages = [known[c] for c in cited] or look_up(claim)
            verdict = _judge(claim, passages, rarity)
            if judge and passages:
                verdict = _ask(judge, claim, passages, verdict)
        claims.append(
            ClaimVerdict(
                sentence, verdict.status, verdict.score, cited, verdict.chunk_id, verdict.numbers, verdict.reason
            )
        )
    return GroundingReport(claims)


def verify_answer_grounding(
    answer: str, retrieved_hits: list[RetrievalHit], judge: Asker | None = None
) -> GroundingReport:
    """Checks an answer against the chunks that were given to the model. Citing any other is an error."""
    evidence = {h.chunk_id: _Evidence(h.chunk_id, h.text, f"{h.title} > {h.section}") for h in retrieved_hits}
    return _check(answer, evidence, lambda claim: list(evidence.values()), lambda word: 1.0, judge)


def check_answer(
    answer: str, retriever: HybridGraphRetriever, top_k: int = 5, judge: Asker | None = None
) -> GroundingReport:
    """Checks an answer against the whole index, looking up evidence for each sentence separately."""

    def evidence(chunk: Chunk) -> _Evidence:
        around = (c.text for c in retriever.nearby(chunk.chunk_id) if c is not chunk)
        return _Evidence(chunk.chunk_id, chunk.text, f"{chunk.title} > {chunk.section}", "\n\n".join(around))

    def look_up(claim: str) -> list[_Evidence]:
        found = [h.chunk_id for h in retriever.search(claim, top_k=top_k)]
        # The passage with the claim's numbers may use other words, so look for it separately.
        if numbers := _numbers(claim):
            exact = (c.chunk_id for c in retriever.matching(claim) if numbers <= _numbers(c.text))
            found = [*islice(exact, 1), *found, *islice(exact, 2)]
        return [evidence(retriever.chunks[c]) for c in dict.fromkeys(found)]

    cited = {c for sentence in split_claims(answer) for c in _split_citations(sentence)[1]}
    known = {c: evidence(retriever.chunks[c]) for c in cited if c in retriever.chunks}
    return _check(answer, known, look_up, retriever.rarity, judge)
