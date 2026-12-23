"""Checks an answer, sentence by sentence, against the text it should be based on.

This compares words, not meaning. It catches citations that point to nothing, numbers and names
that the evidence does not contain, flipped negations and reversed relations. It does not
understand paraphrase, so treat "unsupported" as "go and look", not as "false".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from graph_rag.ingest import RELATION_KIND, extract_entities, extract_relations
from graph_rag.retriever import HybridGraphRetriever, RetrievalHit
from graph_rag.text import prose, split_sentences, strip_markup, tokenize

SUPPORTED, WEAK, UNSUPPORTED = "SUPPORTED", "WEAKLY_SUPPORTED", "UNSUPPORTED"

_CITATION = re.compile(r"\[chunk:\s*([^\]]+?)\s*\]")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%)?")
_NEGATION = re.compile(r"\b(?:not|no|never|none|cannot|without|neither|nor)\b|n't\b", re.IGNORECASE)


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


def _judge(claim: str, evidence: dict[str, str]) -> tuple[str, float, str | None, list[str], str]:
    """Compares one claim with evidence. Returns status, overlap, closest chunk, numbers, reason."""
    if not evidence:
        return UNSUPPORTED, 0.0, None, [], "Nothing in the documents matches this"

    terms = set(tokenize(claim))
    combined = "\n\n".join(evidence.values())
    known = set(tokenize(combined))
    overlap = len(terms & known) / max(1, len(terms))
    sentences = [(cid, s) for cid, text in evidence.items() for s in split_sentences(prose(text)) or [text]]
    closest, sentence = max(sentences, key=lambda item: len(terms & set(tokenize(item[1]))))

    def reject(reason: str, numbers: list[str] | None = None) -> tuple[str, float, str, list[str], str]:
        return UNSUPPORTED, overlap * 0.35, closest, numbers or [], reason

    numbers = sorted(_numbers(claim) - _numbers(combined))
    if numbers:
        return reject(f"{_list(numbers)} {'does' if len(numbers) == 1 else 'do'} not appear in the source", numbers)

    unknown = [name for name in extract_entities(claim) if not set(tokenize(name)) <= known]
    if unknown:
        return reject(f"{_list(unknown)} {'does' if len(unknown) == 1 else 'do'} not appear in the source")

    stated = _relations(combined)
    for subject, kind, obj in _relations(claim):
        if (obj, kind, subject) in stated and (subject, kind, obj) not in stated:
            return reject("The source says this the other way round")

    if overlap >= 0.45 and bool(_NEGATION.search(claim)) != bool(_NEGATION.search(sentence)):
        return reject("One of the claim and the source says \"not\", the other does not")

    if overlap >= 0.6:
        return SUPPORTED, overlap, closest, [], ""
    share = f"{len(terms & known)} of {len(terms)} words match the source"
    if overlap >= 0.3:
        return WEAK, overlap, closest, [], f"Only {share}"
    return UNSUPPORTED, overlap, closest, [], f"Only {share}"


def _check_claim(sentence: str, retrieved: dict[str, str], citable: dict[str, str]) -> ClaimVerdict | None:
    cited = [c.strip() for group in _CITATION.findall(sentence) for c in group.split(",")]
    claim = re.sub(r"\s+([.,;!?])", r"\1", _CITATION.sub("", sentence)).strip()
    if not tokenize(claim):
        return None
    missing = [c for c in cited if c not in citable]
    if missing:
        reason = f"Cites {_list(missing)}, which is not among the sources"
        return ClaimVerdict(sentence, UNSUPPORTED, 0.0, cited, None, [], reason)
    if cited:
        return ClaimVerdict(sentence, *_reorder(cited, _judge(claim, {c: citable[c] for c in cited})))
    # Without a citation, one passage has to support the whole claim, not a mix of several.
    order = {SUPPORTED: 2, WEAK: 1, UNSUPPORTED: 0}
    verdicts = [_judge(claim, {cid: text}) for cid, text in retrieved.items()] or [_judge(claim, {})]
    # On a tie, the shorter reason is the one that lists fewer missing names.
    best = max(verdicts, key=lambda v: (order[v[0]], v[1], -len(v[4])))
    return ClaimVerdict(sentence, *_reorder([], best))


def _reorder(cited: list[str], verdict: tuple) -> tuple:
    status, overlap, closest, numbers, reason = verdict
    return status, overlap, cited, closest, numbers, reason


def verify_answer_grounding(answer: str, retrieved_hits: list[RetrievalHit]) -> GroundingReport:
    """Checks an answer against the chunks that were given to the model. Citing any other is an error."""
    evidence = {h.chunk_id: h.text for h in retrieved_hits}
    checked = (_check_claim(s, evidence, evidence) for s in split_claims(answer))
    return GroundingReport([c for c in checked if c])


def check_answer(answer: str, retriever: HybridGraphRetriever, top_k: int = 5) -> GroundingReport:
    """Checks an answer against the whole index, looking up evidence for each sentence separately."""
    citable = {cid: chunk.text for cid, chunk in retriever.chunks.items()}
    claims = []
    for sentence in split_claims(answer):
        hits = retriever.search(_CITATION.sub("", sentence), top_k=top_k)
        claims.append(_check_claim(sentence, {h.chunk_id: h.text for h in hits}, citable))
    return GroundingReport([c for c in claims if c])
