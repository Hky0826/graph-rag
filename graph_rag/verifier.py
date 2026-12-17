from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from graph_rag.retriever import RetrievalHit, _tokenize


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
        return {
            "grounding_score": round(self.grounding_score, 4),
            "supported_count": self.supported_count,
            "weak_count": self.weak_count,
            "unsupported_count": self.unsupported_count,
            "has_hallucinations": self.has_hallucinations,
            "claims": [
                {
                    "sentence": c.sentence,
                    "status": c.status,
                    "support_score": round(c.support_score, 3),
                    "cited_chunks": c.cited_chunks,
                    "best_evidence_chunk": c.best_evidence_chunk,
                    "missing_numbers": c.missing_numbers,
                    "reason": c.reason,
                }
                for c in self.claims
            ],
        }


def verify_answer_grounding(
    answer: str, retrieved_hits: list[RetrievalHit]
) -> GroundingReport:
    """
    Decomposes an answer into sentences, checks [chunk:ID] provenance, numeric fidelity,
    and lexical/entity entailment against retrieved evidence chunks.
    """
    evidence_map = {h.chunk_id: h.text for h in retrieved_hits}
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        if s.strip()
    ]

    claims: list[ClaimVerdict] = []
    for sent in sentences:
        cited = re.findall(r"\[chunk:([A-Za-z0-9_#-]+)\]", sent)
        clean_sent = re.sub(r"\[chunk:[A-Za-z0-9_#-]+\]", "", sent).strip()
        sent_tokens = set(_tokenize(clean_sent))
        sent_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", clean_sent))

        # Check invalid citations immediately
        unknown_cites = [c for c in cited if c not in evidence_map]
        if unknown_cites:
            claims.append(
                ClaimVerdict(
                    sentence=sent,
                    status="UNSUPPORTED",
                    support_score=0.0,
                    cited_chunks=cited,
                    best_evidence_chunk=None,
                    reason=f"Fabricated chunk citation(s): {unknown_cites}",
                )
            )
            continue

        candidate_ids = cited if cited else list(evidence_map.keys())
        best_cid = None
        best_score = 0.0
        best_missing_nums: list[str] = []

        for cid in candidate_ids:
            ev_text = evidence_map[cid]
            ev_tokens = set(_tokenize(ev_text))
            ev_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", ev_text))
            overlap = len(sent_tokens & ev_tokens) / max(1, len(sent_tokens))
            missing_nums = sorted(sent_nums - ev_nums)
            # Penalize fabricated numeric facts not present in the evidence chunk
            adj_score = overlap * (0.35 if missing_nums else 1.0)
            if adj_score > best_score:
                best_score = adj_score
                best_cid = cid
                best_missing_nums = missing_nums

        if best_missing_nums:
            status = "UNSUPPORTED"
            reason = f"Numeric claim(s) {best_missing_nums} not grounded in evidence"
        elif best_score >= 0.45:
            status = "SUPPORTED"
            reason = f"Entailed by {best_cid} (overlap={best_score:.2f})"
        elif best_score >= 0.25:
            status = "WEAKLY_SUPPORTED"
            reason = f"Partial overlap with {best_cid} ({best_score:.2f})"
        else:
            status = "UNSUPPORTED"
            reason = f"Insufficient evidence overlap ({best_score:.2f})"

        claims.append(
            ClaimVerdict(
                sentence=sent,
                status=status,
                support_score=best_score,
                cited_chunks=cited,
                best_evidence_chunk=best_cid,
                missing_numbers=best_missing_nums,
                reason=reason,
            )
        )

    supported = sum(1 for c in claims if c.status == "SUPPORTED")
    weak = sum(1 for c in claims if c.status == "WEAKLY_SUPPORTED")
    unsupported = sum(1 for c in claims if c.status == "UNSUPPORTED")
    total = max(1, len(claims))
    score = (supported + 0.5 * weak) / total

    return GroundingReport(
        grounding_score=score,
        supported_count=supported,
        weak_count=weak,
        unsupported_count=unsupported,
        has_hallucinations=unsupported > 0,
        claims=claims,
    )
