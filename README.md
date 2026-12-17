# graph-rag

A **Knowledge-Graph Hybrid RAG Engine & Claim Grounding Verifier** in Python combining 3-way Reciprocal Rank Fusion (Dense Cosine + Okapi BM25 + Multi-Hop Graph Traversal), label-propagation community detection, sentence-level hallucination verification, and a live Web Graph Explorer.

## Key Engineering Highlights

- **Entity & Triple Extraction (`graph_rag/ingest.py`):** Layout-aware markdown/section chunking paired with typed relational triple extraction (`USES`, `AFFECTS`, `DEPENDS_ON`, `IS_A`, `CO_OCCURS`).
- **Knowledge Graph & Community Detection (`graph_rag/graph.py`):** Multi-hop BFS/beam propagation with decay scoring (`traverse_multi_hop`) surfacing bridge chunks missed by keyword search, plus deterministic label-propagation community clustering (`detect_communities`).
- **3-Way Hybrid RRF (`graph_rag/retriever.py`):** Fuses Dense vector, Okapi BM25, and Multi-Hop Graph rankings via Reciprocal Rank Fusion ($k=60$) with explicit graph reasoning path provenance.
- **Sentence-Level Hallucination Verifier (`graph_rag/verifier.py`):** Decomposes answers into claims, checks `[chunk:ID]` citation provenance, flags fabricated numbers (`UNSUPPORTED`), and computes overall grounding scores.
- **Interactive Web Explorer (`graph_rag/server.py`):** Built-in HTTP server with `/api/graph`, `/api/query`, and a browser explorer.

## Measured Verification (`pytest -v` & `demo`)

- `pytest -v`: **4 passed in 0.60s** (zero-keyword multi-hop bridge chunk discovery, community detection, numeric/citation hallucination detection, and HTTP API round-trip).
- `python -m graph_rag.cli demo`:
  - Grounded answer: `score=1.00, hallucinations=False`
  - Hallucinated answer: `score=0.50, hallucinations=True` (`UNSUPPORTED: Numeric claim(s) ['42.5'] not grounded in evidence`)

## Quickstart

```bash
pytest -v
python -m graph_rag.cli demo
python -m graph_rag.cli serve --port 8095
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the 3-way retrieval and grounding pipeline diagram.
