"""A few pages about a made-up platform, used when no documents are given."""
from __future__ import annotations

from graph_rag.retriever import Embedder, HybridGraphRetriever

QUESTION = "How does AuroraRouter protect BillingDB?"

# The second sentence is invented, so that the claim check has something to find.
ANSWER = (
    "AuroraRouter uses TokenVault to sign requests. "
    "BillingDB achieves 42.5% lower latency through QuantumCache. "
    "TokenVault mitigates ReplayStorm attacks on BillingDB [chunk:storage.md#c1]."
)

DOCUMENTS = {
    "gateway.md": """# Gateway

AuroraRouter is the public entry point for all API traffic. AuroraRouter uses TokenVault to sign
requests before they reach an internal service.

## Keys

TokenVault employs ChaCha20 with 256 bit keys. Keys rotate every 24 hours. A service that holds an
old key has 10 minutes to fetch a new one before TokenVault rejects its requests.
""",
    "storage.md": """# Storage

TokenVault mitigates ReplayStorm attacks on BillingDB by giving each signature a nonce. BillingDB
accepts a nonce once and refuses it after that.

## Durability

BillingDB stores ledger entries with 99.99% durability. Entries are never updated, only appended.
BillingDB depends on LedgerQueue to order writes.
""",
    "streaming.md": """# Streaming

LedgerQueue runs on StreamCore with 3 replicas. StreamCore requires ZoneKeeper for leader election,
so a ZoneKeeper outage stops new ledger writes.

To see how far a consumer is behind:

```
streamcore lag --group ledger
```
""",
    "search.md": """# Search

CatalogSearch uses VectorShard for similarity queries. VectorShard runs on StreamCore and rebuilds
its index every night.
""",
    "alerts.md": """# Alerts

PagerHub calls SlackRelay when a service misses its latency target for 10 minutes. PagerHub reads
from StreamCore. SlackRelay does not retry, so PagerHub also sends an email.
""",
}


def demo_retriever(embed: Embedder | None = None) -> HybridGraphRetriever:
    retriever = HybridGraphRetriever(embed)
    for doc_id, text in DOCUMENTS.items():
        retriever.index_document(doc_id, text)
    return retriever
