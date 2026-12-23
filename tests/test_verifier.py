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


def test_names_may_come_from_the_heading_or_the_passage_before():
    r = HybridGraphRetriever()
    r.index_document("limits.md", "# TokenVault\n\n## Limits\n\nIt accepts at most 40 requests per second.")
    [claim] = check_answer("TokenVault accepts at most 40 requests per second.", r).claims
    assert claim.status == "SUPPORTED"


def test_numbers_are_looked_up_even_if_other_passages_fit_better():
    r = HybridGraphRetriever()
    for i in range(12):
        r.index_document(f"{i}.md", f"The English band requirement depends on the course. Course {i} is popular.")
    r.index_document("band.md", "Applicants need Band 3.5, or an equal result in another test.")
    [claim] = check_answer("The English requirement for applicants is Band 3.5.", r).claims
    assert claim.best_evidence_chunk == "band.md#c1"
    assert claim.missing_numbers == []


def test_reason_names_what_the_source_lacks(retriever):
    [claim] = check_answer("AuroraRouter uses TokenVault to compress images.", retriever).claims
    assert "compress" in claim.reason and "image" in claim.reason


@pytest.mark.parametrize(
    "answer, status", [("yes", "SUPPORTED"), ("no", "UNSUPPORTED"), ("unknown", "UNSUPPORTED")]
)
def test_a_judge_decides_from_the_passages(retriever, answer, status):
    asked = []

    def judge(claim, passages):
        asked.append((claim, passages))
        return answer

    text = "Requests get signed with a key from the vault. [chunk:docs/gateway.md#c1]"
    [claim] = check_answer(text, retriever, judge=judge).claims
    assert claim.status == status
    [(said, passages)] = asked
    assert "[chunk" not in said
    assert len(passages) == 1 and "AuroraRouter uses TokenVault" in passages[0]


def test_a_judge_is_not_asked_about_a_source_that_does_not_exist(retriever):
    def judge(claim, passages):
        raise AssertionError

    assert check_answer("It is fast [chunk:nope#c1].", retriever, judge=judge).has_unsupported
