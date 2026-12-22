"""Lexical grounding check for generated answers.

This is a fast, dependency-free heuristic, not a fact checker. It catches citations that point to
nothing, numbers and names that the evidence does not contain, flipped negations and reversed
relations. It cannot judge paraphrases or reasoning: use an NLI model or an LLM judge for that.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from graph_rag.ingest import Chunk, clean_markdown, extract_entities, extract_triples, split_sentences
from graph_rag.retriever import RetrievalHit, _tokenize

_CITATION = re.compile(r"\[chunk:\s*([^\]]+?)\s*\]")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%)?")
_NEGATION = re.compile(r"\b(?:not|no|never|none|cannot|without|neither|nor)\b|n't\b", re.IGNORECASE)


@dataclass
class ClaimVerdict:
    sentence: str
    status: str  # "SUPPORTED" | "WEAKLY_SUPPORTED" | "UNSUPPORTED"
    support_score: float
    cited_chunks: list[str]
    best_evidence_chunk: str | None
    missing_numbers: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class GroundingReport:
    grounding_score: float
    supported_count: int
    weak_count: int
    unsupported_count: int
    has_hallucinations: bool
    claims: list[ClaimVerdict]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["grounding_score"] = round(self.grounding_score, 4)
        for claim in out["claims"]:
            claim["support_score"] = round(claim["support_score"], 3)
        return out


def _numbers(text: str) -> set[str]:
    found = set()
    for digits, percent in _NUMBER.findall(text):
        value = digits.replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        found.add(value + ("%" if percent else ""))
    return found


def _terms(text: str) -> set[str]:
    """Tokens with a plural "s" removed, so that "attack" matches "attacks"."""
    return {t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in _tokenize(text)}


def _relations(text: str) -> set[tuple[str, str, str]]:
    return {
        (t.subject.lower(), t.relation.split(":")[0], t.obj.lower())
        for t in extract_triples(Chunk("claim", "claim", "root", text))
        if t.relation != "CO_OCCURS" and not t.relation.startswith("IS_A")
    }


def _split_claims(answer: str) -> list[str]:
    """Splits into sentences, keeping a citation written after the full stop with its sentence."""
    claims: list[str] = []
    # LLM answers are often lists: drop the markers so "1." is not read as a numeric claim.
    lines = [clean_markdown(re.sub(r"^\s*(?:#{1,6}|[-*+]|\d+[.)])\s+", "", line)) for line in answer.splitlines()]
    for sentence in split_sentences("\n".join(lines)):
        lead = re.match(rf"(?:{_CITATION.pattern}[\s.,;]*)+", sentence)
        if lead and claims:
            claims[-1] += " " + lead.group(0).strip()
            sentence = sentence[lead.end() :].strip()
        if sentence:
            claims.append(sentence)
    return claims


def _check(claim: str, evidence: list[tuple[str, str]]) -> tuple[str, float, str | None, list[str], str]:
    """Compares one claim with (chunk_id, text) evidence. Returns status, score, chunk, numbers, reason."""
    if not evidence:
        return "UNSUPPORTED", 0.0, None, [], "No evidence was retrieved"

    terms = _terms(claim)
    combined = " ".join(text for _, text in evidence)
    combined_terms = _terms(combined)
    score = len(terms & combined_terms) / max(1, len(terms))

    # The single evidence sentence closest to the claim, used for the contradiction checks.
    sentences = [(cid, s) for cid, text in evidence for s in split_sentences(text)]
    best_cid, best_sentence = max(sentences, key=lambda item: len(terms & _terms(item[1])))

    missing_numbers = sorted(_numbers(claim) - _numbers(combined))
    if missing_numbers:
        reason = f"Numeric claim(s) {missing_numbers} not found in evidence"
        return "UNSUPPORTED", score * 0.35, best_cid, missing_numbers, reason

    unknown = [name for name in extract_entities(claim) if not _terms(name) <= combined_terms]
    # A capitalized first word is usually just the start of the sentence.
    unknown = [n for n in unknown if not (claim.startswith(n) and re.fullmatch(r"[A-Z][a-z]+", n))]
    if unknown:
        return "UNSUPPORTED", score * 0.35, best_cid, [], f"Name(s) {unknown} not found in evidence"

    reversed_ = [
        (s, o)
        for s, rel, o in _relations(claim)
        if (o, rel, s) in _relations(combined) and (s, rel, o) not in _relations(combined)
    ]
    if reversed_:
        subject, obj = reversed_[0]
        reason = f"Relation is reversed: evidence says '{obj}' acts on '{subject}'"
        return "UNSUPPORTED", score * 0.35, best_cid, [], reason

    if score >= 0.45 and bool(_NEGATION.search(claim)) != bool(_NEGATION.search(best_sentence)):
        reason = f"Negation differs from the closest evidence sentence in {best_cid}"
        return "UNSUPPORTED", score * 0.35, best_cid, [], reason

    if score >= 0.6:
        return "SUPPORTED", score, best_cid, [], f"Terms found in {best_cid} (overlap={score:.2f})"
    if score >= 0.3:
        return "WEAKLY_SUPPORTED", score, best_cid, [], f"Partial overlap with {best_cid} ({score:.2f})"
    return "UNSUPPORTED", score, best_cid, [], f"Insufficient evidence overlap ({score:.2f})"


def verify_answer_grounding(answer: str, retrieved_hits: list[RetrievalHit]) -> GroundingReport:
    """Splits an answer into sentence claims and checks each against the retrieved chunks."""
    evidence_map = {h.chunk_id: h.text for h in retrieved_hits}

    claims: list[ClaimVerdict] = []
    for sentence in _split_claims(answer):
        cited = [c.strip() for group in _CITATION.findall(sentence) for c in group.split(",")]
        clean = re.sub(r"\s+([.,;!?])", r"\1", _CITATION.sub("", sentence)).strip()
        if not _terms(clean) and not _numbers(clean):
            continue

        unknown_cites = [c for c in cited if c not in evidence_map]
        if unknown_cites:
            status, score, best, missing = "UNSUPPORTED", 0.0, None, []
            reason = f"Citation(s) not among the retrieved chunks: {unknown_cites}"
        elif cited:
            status, score, best, missing, reason = _check(clean, [(c, evidence_map[c]) for c in cited])
        else:
            # Without a citation the claim must be supported by one chunk, not a mix of several.
            results = [_check(clean, [item]) for item in evidence_map.items()] or [_check(clean, [])]
            order = {"SUPPORTED": 2, "WEAKLY_SUPPORTED": 1, "UNSUPPORTED": 0}
            status, score, best, missing, reason = max(results, key=lambda r: (order[r[0]], r[1]))

        claims.append(ClaimVerdict(sentence, status, score, cited, best, missing, reason))

    supported = sum(c.status == "SUPPORTED" for c in claims)
    weak = sum(c.status == "WEAKLY_SUPPORTED" for c in claims)
    unsupported = sum(c.status == "UNSUPPORTED" for c in claims)
    score = (supported + 0.5 * weak) / max(1, len(claims))
    return GroundingReport(score, supported, weak, unsupported, unsupported > 0, claims)
