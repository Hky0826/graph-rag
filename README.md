# graph-rag

Point it at a folder of docs. It gives you a search that quotes the source, an index of every named
thing in there with how they relate, and a way to check whether what an LLM wrote about those docs
is actually in them.

It runs locally, in plain Python, with nothing else to install: no API key, no vector database, no
model download. It reads Markdown, reStructuredText and text files.

![Search results for a question about Flask's documentation, with a map of related names](docs/search.png)

## Try it

```bash
pip install git+https://github.com/Hky0826/graph-rag

graph-rag serve path/to/docs     # then open http://127.0.0.1:8095
```

Leave out the path to get a small demo. Everything also works from the terminal:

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

## With a coding assistant

`graph-rag mcp` serves the same three things (search, connections, answer check) over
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

Out of the box, search goes by words and spelling. To search by meaning, pass a function that turns
text into a vector, for example `HybridGraphRetriever(embed=model.encode)` with
sentence-transformers.

## Checking an answer

![Three sentences checked against the demo documents, one of them flagged](docs/check.png)

The check compares words. It notices numbers and names that aren't in the source, citations to
passages that don't exist, a "not" that came or went, and "A uses B" turned into "B uses A". It can't
tell that a paraphrase is correct, and it won't catch a false sentence made of the right words. Read
a flag as "go and look".

## How it finds things

Documents are cut into passages at headings. Three rankings are made: BM25 over the words, cosine
similarity over vectors, and a walk through a graph of names. They are merged with reciprocal rank
fusion.

The graph comes from pattern matching. Capitalized names become nodes, "X uses Y" and about 30
similar phrases become arrows, and names in the same paragraph get a weaker link. That works well
for docs about services, libraries and products, and poorly for prose with few proper names. It is
English only.

Does the graph help search? On real docs, not measurably. These are 36 questions about Flask's docs, scored by whether a
right page is among the first results:

| | top 1 | top 3 | top 5 |
|---|---|---|---|
| keyword (BM25) | 0.75 | 0.89 | 0.92 |
| hashed vectors | 0.67 | 0.81 | 0.92 |
| graph | 0.17 | 0.17 | 0.17 |
| keyword + vectors | 0.81 | 0.97 | 0.97 |
| all three, equal weight | 0.69 | 0.94 | 0.97 |
| all three, default weights | 0.81 | 0.97 | 0.97 |

So by default the graph gets a small say in the ranking, and its main job is showing how things
connect. It does help when the answer is spread over several pages that name each other: on a small
made-up set of such questions, the share of needed pages in the top 5 goes from 0.89 to 0.97.

The weights were picked using these same questions, so expect somewhat lower numbers on your own
docs. [`benchmarks/`](benchmarks) has both sets and the script.

## Good to know

- The index lives in memory and is rebuilt at each start. Flask's docs (76 files) take under a second.
- The web page has no login. It listens on 127.0.0.1 unless you change `--host`.

## Working on it

```bash
pip install -e . pytest
pytest
```

The code is MIT licensed. The web page ships with IBM Plex, which is under the
[SIL Open Font License](graph_rag/static/PLEX-LICENSE.txt).
