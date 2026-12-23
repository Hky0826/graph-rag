import pytest

from graph_rag import HybridGraphRetriever


@pytest.fixture
def retriever():
    r = HybridGraphRetriever()
    r.index_document("gateway.md", "# Gateway\n\nAuroraRouter uses TokenVault for request signing.")
    r.index_document("storage.md", "# Storage\n\nTokenVault mitigates ReplayStorm attacks on BillingDB.")
    r.index_document("kitchen.md", "# Kitchen\n\nThe kettle is on the second floor.")
    return r


def test_plural_and_heading_words_match(retriever):
    assert retriever.search("signing a request")[0].doc_id == "gateway.md"
    assert retriever.search("kitchens")[0].doc_id == "kitchen.md"


def test_graph_reaches_passages_that_share_no_words_with_the_query(retriever):
    query = "What is behind AuroraRouter?"
    keyword_only = retriever.search(query, weights={"keyword": 1})
    assert [h.doc_id for h in keyword_only] == ["gateway.md"]
    storage = next(h for h in retriever.search(query) if h.doc_id == "storage.md")
    assert "graph" in storage.ranks
    assert [e.relation for e in storage.path][0] == "uses"


def test_connections_read_in_order(retriever):
    [path] = retriever.connections("How does AuroraRouter protect BillingDB?")
    steps = [retriever.describe(e) for e in path]
    assert {steps[0]["source"], steps[-1]["target"], steps[0]["target"]} >= {"AuroraRouter", "TokenVault"}
    assert steps[0]["where"][0].count(":") == 1


def test_names_match_whole_words_only(retriever):
    retriever.index_document("ai.md", "Mesh uses AI. Everyone likes AI.")
    assert retriever.graph.entities_in("How does the chain work?") == []
    assert retriever.graph.entities_in("is ai involved?") == ["ai"]


def test_words_mostly_written_in_lower_case_are_not_names():
    r = HybridGraphRetriever()
    r.index_document("a.md", "Each Request uses Flask. A request is short. The request ends. Flask sees the request.")
    assert "request" not in r.graph.nodes


def test_graph_is_rebuilt_after_indexing_more(retriever):
    assert "stream" not in retriever.graph.nodes
    retriever.index_document("more.md", "BillingDB depends on StreamCore.")
    assert "streamcore" in retriever.graph.nodes


def test_custom_embedding_is_used():
    def embed(texts):
        return [[1.0, 0.0] if "cat" in text.lower() or "feline" in text else [0.0, 1.0] for text in texts]

    r = HybridGraphRetriever(embed)
    r.index_document("a.md", "The cat sleeps.")
    r.index_document("b.md", "The car is parked.")
    assert r.search("feline")[0].doc_id == "a.md"


def test_neighborhood_links_everything_without_a_tangle():
    r = HybridGraphRetriever()
    r.index_document("a.md", "We run AlphaOne, BetaTwo, GammaThree and DeltaFour together.")
    drawn = r.graph.neighborhood(["alphaone"])
    assert len(drawn["nodes"]) == 4
    assert len(drawn["edges"]) == 3  # a tree, although all six pairs co-occur


def test_communities_separate_unrelated_names():
    r = HybridGraphRetriever()
    r.index_document("a.md", "ServiceA calls ServiceB. ServiceB uses CacheA.")
    r.index_document("b.md", "EngineX uses IndexY. IndexY stores in DiskZ.")
    assert sorted(sorted(c) for c in r.graph.communities()) == [
        ["cachea", "servicea", "serviceb"],
        ["diskz", "enginex", "indexy"],
    ]


def test_edge_cases(retriever):
    assert retriever.search("") == []
    assert retriever.search("zzzqqq") == []
    assert retriever.search("kettle", top_k=0) == []
    assert HybridGraphRetriever().search("anything") == []


def test_other_word_forms_and_typos_match(retriever):
    assert retriever.search("where do they sign it")[0].doc_id == "gateway.md"
    assert retriever.search("ketle")[0].doc_id == "kitchen.md"


def test_indexing_a_document_again_replaces_it(retriever):
    before = len(retriever.chunks)
    retriever.index_document("kitchen.md", "# Kitchen\n\nThe MokaPot uses PaperFilter.")
    assert len(retriever.chunks) == before
    assert retriever.search("kettle") == []
    assert "mokapot" in retriever.graph.nodes
    retriever.remove_document("kitchen.md")
    assert "mokapot" not in retriever.graph.nodes
    assert retriever.passages("kitchen.md") == []


def test_one_long_page_does_not_fill_the_results():
    r = HybridGraphRetriever()
    r.index_document("long.md", "\n\n".join(f"## Part {i}\n\nA lantern hangs here." for i in range(9)))
    r.index_document("short.md", "Somewhere in this rather different page a lantern is mentioned.")
    assert [h.doc_id for h in r.search("lantern")] == ["long.md", "long.md", "short.md"]
