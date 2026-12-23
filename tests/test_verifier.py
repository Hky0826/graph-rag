import pytest

from graph_rag import HybridGraphRetriever, check_answer, verify_answer_grounding


@pytest.fixture
def retriever():
    r = HybridGraphRetriever()
    r.index_document("docs/gateway.md", "AuroraRouter uses TokenVault for request signing. Keys have 256 bits.")
    r.index_document("docs/storage.md", "TokenVault mitigates ReplayStorm attacks on BillingDB.")
    return r


@pytest.mark.parametrize(
    "claim, reason",
    [
        ("AuroraRouter uses TokenVault [chunk:docs/nope.md#c1].", "not among the sources"),
        ("AuroraRouter does not use TokenVault for request signing.", "not"),
        ("TokenVault uses AuroraRouter for request signing.", "other way round"),
        ("AuroraRouter uses QuantumCache for request signing.", "QuantumCache"),
        ("Keys have 512 bits.", "512"),
        ("The office closes early on Fridays in summer.", "Fridays"),
        ("Xylophones.", "Nothing in the documents"),
    ],
)
def test_unsupported(retriever, claim, reason):
    [verdict] = check_answer(claim, retriever).claims
    assert verdict.status == "UNSUPPORTED"
    assert reason in verdict.reason


@pytest.mark.parametrize(
    "answer, count",
    [
        ("AuroraRouter uses TokenVault for request signing [chunk:docs/gateway.md#c1].", 1),
        ("AuroraRouter uses TokenVault for request signing. [chunk:docs/gateway.md#c1]", 1),
        ("1. **AuroraRouter** uses TokenVault.\n2. TokenVault mitigates ReplayStorm attacks.", 2),
    ],
)
def test_supported(retriever, answer, count):
    report = check_answer(answer, retriever)
    assert [c.status for c in report.claims] == ["SUPPORTED"] * count
    assert report.grounding_score == 1 and not report.has_unsupported


def test_given_hits_only_those_may_be_cited(retriever):
    hits = [h for h in retriever.search("AuroraRouter") if h.doc_id == "docs/gateway.md"]
    answer = "TokenVault mitigates ReplayStorm attacks on BillingDB [chunk:docs/storage.md#c1]."
    assert verify_answer_grounding(answer, hits).has_unsupported
    assert not check_answer(answer, retriever).has_unsupported


def test_nothing_to_check(retriever):
    assert check_answer("", retriever).claims == []
    assert verify_answer_grounding("Something is said.", []).has_unsupported
