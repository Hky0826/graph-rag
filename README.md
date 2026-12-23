# graph-rag

Point it at a folder of docs, or at a GitHub link. It gives you a search that quotes the source, an index of every named
thing in there with how they relate, and a way to check whether what an LLM wrote about those docs
is actually in them.

It runs locally, in plain Python, with nothing else to install: no API key, no vector database, no
model download. It reads Markdown, reStructuredText and text files. If you already run a local
model, for example with Ollama, it can use that to search by meaning too.

![Search results for a question about Flask's documentation, with a map of related names](docs/search.png)

## Try it

```bash
pip install git+https://github.com/Hky0826/graph-rag

graph-rag serve path/to/docs     # then open http://127.0.0.1:8095
graph-rag serve https://github.com/pallets/flask
```

A link to a repository uses its `docs` folder. Link to another folder, branch or tag to use that.
Only public repositories work.

Leave out the path to get a small demo. You can keep it open while you write: files that change are
picked up on the next search. Everything also works from the terminal:

```console
$ graph-rag query "How does Flask relate to WSGI?" flask/docs -k 1
Flask uses Werkzeug (design.rst:83).  Werkzeug implements WSGI (installation.rst:14).
...

$ graph-rag verify "Flask uses Werkzeug. Flask uses Mustache." flask/docs
ok    Flask uses Werkzeug.
no    Flask uses Mustache.
      Mustache does not appear in the source
```

`verify` exits with 1 when something is unsupported, so you can use it in a script. It also takes
`@file` or `-` for standard input.

## Searching by meaning

By default a question has to share words with the page that answers it. Add an embedding model and it
doesn't. With [Ollama](https://ollama.com):

```bash
ollama pull all-minilm
graph-rag serve path/to/docs --semantic all-minilm
```

Any server with an OpenAI-style `/v1/embeddings` endpoint works, such as LM Studio or llama.cpp:
give its address with `--model-url`. If it wants a key, put that in `GRAPH_RAG_API_KEY`. Your
documents are sent to that server, so mind where it runs.

The first start embeds every passage, which takes minutes for big docs on a CPU. The vectors are
kept in `~/.cache/graph-rag`, so after that only changed passages are embedded.

## With a coding assistant

`graph-rag mcp` serves the same things (search, reading a page, connections, answer check) over
[MCP](https://modelcontextprotocol.io). In Claude Code:

```bash
claude mcp add docs -- graph-rag mcp /absolute/path/to/docs
```

Other clients want the same command in their config file:

```json
{ "mcpServers": { "docs": { "command": "graph-rag", "args": ["mcp", "/absolute/path/to/docs"] } } }
```

## From Python

```python
from graph_rag import HybridGraphRetriever, check_answer

docs = HybridGraphRetriever()
docs.index_document("gateway.md", "AuroraRouter uses TokenVault for request signing.")
docs.index_document("storage.md", "TokenVault mitigates ReplayStorm attacks on BillingDB.")

for hit in docs.search("How are requests signed?"):
    print(hit.doc_id, hit.line, hit.text)

print(check_answer("AuroraRouter uses QuantumCache.", docs).claims[0].reason)
# QuantumCache does not appear in the source
```

Indexing the same name again replaces the document, and `remove_document` drops it. To search by
meaning, pass a function that takes a list of texts and returns their vectors, for example
`HybridGraphRetriever(embed=model.encode)` with sentence-transformers.

## Checking an answer

![Three sentences checked against the demo documents, one of them flagged](docs/check.png)

By default the check compares words. It notices numbers and names that aren't in the source, citations
to passages that don't exist, a "not" that came or went, and "A uses B" turned into "B uses A". It
can't tell that a paraphrase is correct, and it won't catch a false sentence made of the right words.
Read a flag as "go and look".

A small local language model does this better. Give `serve`, `verify` or `mcp` one with `--judge`, and
it reads the closest passages for each sentence and decides whether they say the same:

```bash
ollama pull qwen2.5:3b
graph-rag verify @answer.txt path/to/docs --judge qwen2.5:3b
```

On 160 short claims about the four sets of docs below, half of them false:

| | true ones accepted | false ones accepted |
|---|---|---|
| comparing words | 60 of 80 | 24 of 80 |
| with qwen2.5 3B | 68 of 80 | 2 of 80 |

So it lets little through, but still flags some correct sentences. It takes a few seconds for each
sentence on a four-core CPU.

## How it finds things

Documents are cut into passages at headings. Passages are ranked with BM25, over four-letter pieces of
words instead of whole ones, so "scheduling" finds "schedule" and a typo usually doesn't matter. The
page a passage is on counts too. With an embedding model there is a second ranking by vector
similarity, and reciprocal rank fusion merges the two.

The graph comes from pattern matching. Capitalized names become nodes, "X uses Y" and about 30
similar phrases become arrows, and names in the same paragraph get a weaker link. That works well
for docs about services, libraries and products, and poorly for prose with few proper names. It is
English only. It shows how things connect, and doesn't measurably improve the search, so it only gets
a small say in the ranking.

### How well

Share of questions with a right page among the first three results:

| docs | files | questions | default | with an embedding model |
|---|---|---|---|---|
| Flask | 76 | 36 | 0.94 | 0.97 |
| Kubernetes | 589 | 30 | 0.77 | 0.87 |
| Django | 621 | 30 | 0.73 | 0.87 |
| FastAPI | 144 | 30 | 0.83 | 0.97 |

The settings were picked using the first three sets, so FastAPI is the fairest number: its questions
were written before any search was run on those docs. The sets are small, so a few points either way
mean nothing. The model is all-MiniLM-L6-v2, the one Ollama calls `all-minilm`.
[`benchmarks/`](benchmarks) has the questions, the claims and the scripts.

## Good to know

- The index lives in memory and is rebuilt at each start. That takes under a second for Flask's docs
  (76 files) and about five for Django's (621 files).
- The web page has no login. It listens on 127.0.0.1 unless you change `--host`.

## Working on it

```bash
pip install -e . pytest
pytest
```

The code is MIT licensed. The web page ships with IBM Plex, which is under the
[SIL Open Font License](graph_rag/static/PLEX-LICENSE.txt).
