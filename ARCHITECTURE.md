# Architecture

```mermaid
flowchart TB
    Docs["Markdown / text / rst files"] --> Chunk["Chunker"]
    Chunk --> Dense["Vector index (hashed by default, pluggable)"]
    Chunk --> BM25["Okapi BM25 index"]
    Chunk --> KG["Knowledge graph (entities, typed relations)"]
    Query["Question"] --> Dense & BM25 & KG
    KG -->|multi-hop walk| RRF["Reciprocal Rank Fusion (k=60)"]
    Dense --> RRF
    BM25 --> RRF
    KG --> Paths["Paths between the question's entities"]
    RRF --> Hits["Ranked chunks"]
    Hits --> Check["Claim check of an answer (optional)"]
```

| Module | Role |
|---|---|
| `ingest.py` | chunking, entity and relation patterns |
| `graph.py` | entity matching, multi-hop walk, paths, label-propagation communities |
| `retriever.py` | the three rankings and their fusion |
| `verifier.py` | lexical claim check |
| `loader.py`, `cli.py`, `server.py`, `static/` | files, command line, web explorer |

**Graph scoring.** Relevance starts at 1.0 on each entity named in the question and decays by 0.65
per typed hop (co-occurrence links are a third as strong). Entities reached from several of those
starting points add up.
