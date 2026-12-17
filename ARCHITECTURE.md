# `graph-rag` Architecture

```mermaid
flowchart TB
    Docs["Documents"] --> Chunk["Layout-Aware Chunker + Triple Extractor"]
    Chunk --> Dense["Dense Cosine Embeddings"]
    Chunk --> BM25["Okapi BM25 Inverted Index"]
    Chunk --> KG["Knowledge Graph (Entities, Typed Relations, Communities)"]
    Query["User Query"] --> Dense & BM25 & KG
    KG -->|Multi-Hop BFS + Path Provenance| RRF["3-Way Reciprocal Rank Fusion (RRF)"]
    Dense --> RRF
    BM25 --> RRF
    RRF --> Verifier["Sentence-Level Claim Grounding & Numeric Fidelity Verifier"]
    Verifier --> UI["Interactive Graph & Citation Explorer UI"]
```

## Design Highlights

1. **Multi-Hop Bridge Discovery:** When a query references two entities linked only through an intermediate bridge entity across separate documents, `KnowledgeGraph.traverse_multi_hop()` propagates relevance across typed edges (`USES`, `AFFECTS`, `DEPENDS_ON`) and surfaces the exact reasoning path.
2. **Label-Propagation Communities:** `detect_communities()` partitions the knowledge graph into thematic entity clusters without external dependencies.
3. **Sentence-Level Hallucination Verifier:** Splits answers into atomic claims, validates `[chunk:ID]` citations, flags ungrounded numeric claims (e.g., `512` vs `256`), and scores lexical entailment.
