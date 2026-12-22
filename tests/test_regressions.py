import pytest

from graph_rag import HybridGraphRetriever, chunk_document, extract_triples, verify_answer_grounding


@pytest.fixture
def retriever() -> HybridGraphRetriever:
    r = HybridGraphRetriever()
    r.index_document("docs/gateway.md", "AuroraRouter uses TokenVault for request signing.")
    r.index_document("docs/storage.md", "TokenVault mitigates ReplayStorm attacks on BillingDB.")
    return r


def _verdict(r: HybridGraphRetriever, answer: str) -> str:
    return verify_answer_grounding(answer, r.search("AuroraRouter TokenVault BillingDB")).claims[0].status


@pytest.mark.parametrize(
    "answer",
    [
        "AuroraRouter uses TokenVault [chunk:docs/nope.md#c1].",
        "AuroraRouter does not use TokenVault for request signing.",
        "TokenVault uses AuroraRouter for request signing.",
        "AuroraRouter uses QuantumCache for request signing.",
        "AuroraRouter uses TokenVault for 40% faster request signing.",
    ],
)
def test_verifier_rejects_unsupported_claims(retriever: HybridGraphRetriever, answer: str) -> None:
    assert _verdict(retriever, answer) == "UNSUPPORTED"


@pytest.mark.parametrize(
    "answer",
    [
        "AuroraRouter uses TokenVault for request signing [chunk:docs/gateway.md#c1].",
        "AuroraRouter uses TokenVault for request signing. [chunk:docs/gateway.md#c1]",
    ],
)
def test_verifier_reads_citations_with_paths(retriever: HybridGraphRetriever, answer: str) -> None:
    report = verify_answer_grounding(answer, retriever.search("AuroraRouter"))
    assert [c.status for c in report.claims] == ["SUPPORTED"]
    assert report.claims[0].cited_chunks == ["docs/gateway.md#c1"]


def test_entity_matching_uses_whole_words() -> None:
    r = HybridGraphRetriever()
    r.index_document("d", "AI is a field. Mesh uses AI.")
    assert r.graph.match_seed_entities("How does the chain work?") == []


def test_relation_objects_do_not_swallow_following_words() -> None:
    [chunk] = chunk_document("d", "The AuroraRouter uses TokenVault for request signing.")
    typed = [(t.subject, t.obj) for t in extract_triples(chunk) if t.relation != "CO_OCCURS"]
    assert typed == [("AuroraRouter", "TokenVault")]


def test_connections_links_query_entities(retriever: HybridGraphRetriever) -> None:
    [path] = retriever.connections("How does AuroraRouter protect BillingDB?")
    assert path[0] in {"AuroraRouter", "BillingDB"}
    assert "TokenVault" in path


def test_chunker_wraps_long_lines_and_skips_code_fences() -> None:
    chunks = chunk_document("d", "Word uses Thing. " * 100 + "\n\n```\n# Not A Heading\n```\n")
    assert len(chunks) > 1
    assert all(len(c.text) <= 420 for c in chunks)
    assert not any("Heading" in c.text for c in chunks)


def test_duplicate_document_id_is_rejected(retriever: HybridGraphRetriever) -> None:
    with pytest.raises(ValueError):
        retriever.index_document("docs/gateway.md", "Again.")


def test_sentence_opening_words_are_not_entities() -> None:
    from graph_rag import extract_entities

    text = "Instead, call Werkzeug. Check the logs. Flask uses Werkzeug."
    assert extract_entities(text) == ["Werkzeug", "Flask"]


def test_restructuredtext_headings_and_links() -> None:
    text = "Request Context\n===============\n\nFlask uses `Werkzeug`_ and :class:`Request` objects."
    [chunk] = chunk_document("d.rst", text)
    assert chunk.section == "Request Context"
    assert chunk.text == "Flask uses Werkzeug and Request objects."


def test_list_formatted_answers_are_not_read_as_numbers(retriever: HybridGraphRetriever) -> None:
    answer = "1. **AuroraRouter** uses TokenVault for request signing.\n2. TokenVault mitigates ReplayStorm attacks."
    report = verify_answer_grounding(answer, retriever.search("AuroraRouter TokenVault"))
    assert [c.status for c in report.claims] == ["SUPPORTED", "SUPPORTED"]
