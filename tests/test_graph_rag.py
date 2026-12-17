import json
import threading
import urllib.request

from graph_rag import HybridGraphRetriever, verify_answer_grounding
from graph_rag.server import create_server


def test_multihop_graph_surfaces_bridge_chunk_missed_by_bm25() -> None:
    r = HybridGraphRetriever()
    # doc1 links AlphaCore -> BridgeKey.
    # doc2 links BridgeKey -> VaultShield (shares ZERO keywords with the query!).
    # doc3 is a lexical distractor mentioning AlphaCore.
    r.index_document("doc1", "AlphaCore uses BridgeKey for session attestation.")
    r.index_document("doc2", "BridgeKey mitigates ReplayAttack on VaultShield with 99.9% uptime.")
    r.index_document("doc3", "AlphaCore runs diagnostics on LegacyCache.")

    hits = r.search("What is connected to AlphaCore?", top_k=3, max_hops=2)
    ids = [h.chunk_id for h in hits]
    assert "doc2#c1" in ids
    bridge_hit = next(h for h in hits if h.chunk_id == "doc2#c1")
    assert "graph" in bridge_hit.channels
    assert len(bridge_hit.graph_path) >= 3


def test_community_detection_clusters_connected_components() -> None:
    r = HybridGraphRetriever()
    r.index_document("clusterA", "ServiceA calls ServiceB. ServiceB uses CacheA.")
    r.index_document("clusterB", "EngineX uses IndexY. IndexY stores in DiskZ.")
    comms = r.graph.detect_communities()
    assert len(comms) >= 2


def test_claim_grounding_verifier_detects_hallucinations_and_fake_citations() -> None:
    r = HybridGraphRetriever()
    r.index_document("d1", "AuroraRouter uses TokenVault with 256 bit encryption and 99.95% SLA.")
    hits = r.search("AuroraRouter encryption SLA", top_k=2)

    good = "AuroraRouter uses TokenVault with 256 bit encryption [chunk:d1#c1]."
    rep_good = verify_answer_grounding(good, hits)
    assert not rep_good.has_hallucinations
    assert rep_good.grounding_score == 1.0

    bad_num = "AuroraRouter uses TokenVault with 512 bit encryption [chunk:d1#c1]."
    rep_num = verify_answer_grounding(bad_num, hits)
    assert rep_num.has_hallucinations
    assert rep_num.claims[0].status == "UNSUPPORTED"
    assert "512" in rep_num.claims[0].missing_numbers

    bad_cite = "AuroraRouter is quantum safe [chunk:fake#c9]."
    rep_cite = verify_answer_grounding(bad_cite, hits)
    assert rep_cite.has_hallucinations
    assert rep_cite.claims[0].status == "UNSUPPORTED"


def test_web_api_roundtrip() -> None:
    r = HybridGraphRetriever()
    r.index_document("d1", "AuroraRouter uses TokenVault to protect BillingDB.")
    srv = create_server(r, port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/graph") as resp:
            g = json.loads(resp.read().decode("utf-8"))
            assert len(g["nodes"]) >= 3

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/query",
            data=json.dumps({
                "query": "AuroraRouter BillingDB",
                "answer": "AuroraRouter uses TokenVault to protect BillingDB [chunk:d1#c1].",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            assert len(out["hits"]) >= 1
            assert out["verification"]["has_hallucinations"] is False
    finally:
        srv.shutdown()
        srv.server_close()
