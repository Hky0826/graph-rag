# graph-rag

[![CI](https://github.com/Hky0826/graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Hky0826/graph-rag/actions/workflows/ci.yml)

Search your markdown, text and reStructuredText docs with a knowledge graph, BM25 and vector
similarity, see **how the things you asked about are connected**, and check an answer against the
retrieved text. Pure Python, no dependencies, no API key, no model download.

![The web explorer: a question, the claim check and the knowledge graph](docs/explorer.png)

## Quickstart

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/Hky0826/graph-rag

graph-rag demo                                   # built-in example
graph-rag serve path/to/docs                     # web explorer on http://127.0.0.1:8095
graph-rag query "How do blueprints work?" path/to/docs
graph-rag verify "blueprints" @answer.txt path/to/docs   # exit code 1 if a claim is unsupported
```

`serve`, `query` and `verify` use the demo corpus if you give no path.

## As a library

```python
from graph_rag import HybridGraphRetriever, verify_answer_grounding

retriever = HybridGraphRetriever()
retriever.index_document("gateway", "AuroraRouter uses TokenVault for request signing.")
retriever.index_document("storage", "TokenVault mitigates ReplayStorm attacks on BillingDB.")

hits = retriever.search("How does AuroraRouter protect BillingDB?")
paths = retriever.connections("How does AuroraRouter protect BillingDB?")

report = verify_answer_grounding("AuroraRouter uses QuantumCache [chunk:gateway#c1].", hits)
print(report.claims[0].reason)  # Name(s) ['QuantumCache'] not found in evidence
```

The default vector channel hashes words and character trigrams, so it matches spelling rather than
meaning. For semantic search, pass your own model:
`HybridGraphRetriever(embed=model.encode)`.

## How it works

1. **Chunking** splits on headings and paragraphs and keeps the section title.
2. **Graph extraction** finds capitalized names and `Name uses / depends on / mitigates Name`
   statements, and links names that appear together.
3. **Retrieval** ranks chunks three ways (vector, Okapi BM25, multi-hop graph walk) and merges them
   with Reciprocal Rank Fusion. Communities come from label propagation.
4. **Claim check** tests each sentence of an answer against the retrieved chunks.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the diagram.

## Benchmark

20 handwritten questions over 20 short pages about a fictional platform. Half need two or more
pages. Reproduce with `python benchmarks/run.py`.

| Recall@5 | one page | several pages | all |
|---|---|---|---|
| dense only | 1.00 | 0.75 | 0.85 |
| BM25 only | 1.00 | 0.76 | 0.86 |
| graph only | 0.25 | 0.75 | 0.55 |
| dense + BM25 | 1.00 | 0.82 | 0.89 |
| dense + BM25 + graph | 1.00 | 0.85 | 0.91 |

At recall@3 the graph does not help: 0.81 with it and 0.83 without. The corpus is tiny and was
written for this project, so differences of a few hundredths are noise. The graph's clearest
benefit is showing the connecting path, not ranking.

## Limits

- **The claim check is a lexical heuristic, not a fact checker.** It catches citations to chunks that
  were not retrieved, numbers and names missing from the evidence, flipped negations and reversed
  `uses / depends on` statements. It misses wrong claims built from the right words, and it can
  reject correct paraphrases.
- **Graph extraction is pattern based and English only.** It relies on capitalized names, so it works
  best on technical docs about named systems. Lowercase concepts are not graph entities.
- The index lives in memory and is rebuilt on each run.
- The web server has no authentication. Keep it on `127.0.0.1`.

## Development

```bash
pip install -e . pytest
pytest
```

MIT license.
