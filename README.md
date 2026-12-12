<p align="center">
  <img src="assets/logo.svg" alt="Smart Semantic Searcher (3S) logo" width="180">
</p>

<h1 align="center">Smart Semantic Searcher (3S)</h1>

## 💡 What is it?

**Smart Semantic Searcher (3S)** aims to be the shortest path to a hybrid-search
stack that runs on hardware you already own. A laptop CPU is enough to index
and search your documents locally. A single consumer NVIDIA card can speed
up embedding and reranking.

Concretely, it is an easy and efficient front door to **Qdrant hybrid search
with optional reranking**. Dense vectors catch meaning, sparse lexical matching
catches the exact term the dense model glossed over, and Qdrant fuses the two
into one candidate list. With reranking enabled, a cross-encoder reads the
query and each shortlisted passage together to re-score the top of that list.
That combination is what separates a search that finds the right paragraph from
one that finds a vaguely related page — and running it should cost you one
command rather than a cloud contract.

**Running well on consumer-grade hardware is a design constraint, not a side
effect.** The models are small on purpose — 0.6B-class embedders and rerankers,
not 7B ones — and only one service in the stack runs inference. By default,
the first start benchmarks the available hardware and caches the result.
Basic and advanced tune batch sizes and precision. Mini tunes CPU threads
and batch sizes separately for embedding and reranking.

**Your data stays on your machine — that is the reason this project exists.**
No inference call goes out to a hosted AI API, the way AI features are usually
wired: the models run in your own containers, so nothing leaves your machine
or your VPN. Storage follows the same rule — Qdrant is an open-source vector
database you run yourself, on this host or on a remote cluster; either way
your vectors and payloads live on infrastructure you chose, and ownership
stays with you. The one boundary the stack cannot police is the agent on the
other side of MCP: this project keeps its own work on your machine, it cannot
make a cloud-hosted agent private.

## ⚙️ The stack

<p align="center">
  <img src="assets/stack.svg" alt="How the Smart Semantic Searcher stack fits together" width="900">
</p>

## 🛠️ What can I do with this software?

* **Search your own documents semantically.** You hand it text chunks — pages
  from your manuals, notes or reports — and it indexes them by meaning and by
  exact wording. Ask a question in plain language and you get back the
  passages that answer it, ranked best-first.
* **Build a RAG backend without gluing three services together yourself.** The
  retrieval pipeline is fully automated — text chunks in, ranked passages out
  — and every stage of it is a setting to flip, not code to write. You keep
  the decisions that are yours — how to chunk, what to store, when to
  re-ingest.
* **Give a coding agent a private, searchable memory — and let it drive.**
  With the MCP server enabled, Claude Code or any other MCP client operates
  the whole stack in natural language: 28 tools cover everything the API can
  do — create a collection, ingest a file of chunks, search it — with no
  search vendor in the path. The server also ships its own documentation, so
  the same agent can read the docs and explain back to you how it all works.
  What the agent's own model does with the passages it reads is between you
  and that agent.
* **Give that agent the playbook, not just the tools.** The bundled
  `smart-skill/` directory ships a drop-in Agent Skill: copy
  `smart-skill/smart-qdrant-mcp/` into your agent host's skills folder and the
  same agent stops improvising — it picks the right tool for each task,
  respects the confirmation gates around destructive operations, follows
  tested sequences for ingest and reindex, and knows how to recover when a
  call fails. Same agent, same tools — noticeably better with both.
* **Drive it from a browser instead of a terminal.** The built-in web console
  exposes the whole API as a point-and-click surface — run searches with every
  parameter on the table, create and manage collections, ingest points, watch
  live service telemetry. It is the quickest way to feel what the stack can do
  before you automate any of it.
* **Tailor the deployment to your needs.** The stack is composable — the MCP
  server, the web console, the API docs and the embedder's own network
  port are each a switch, so you run only the modules you use and nothing
  unused stays reachable. All three model profiles use the same search API.
  With `basic` and `advanced`, Smart Embedder handles embedding and reranking.
  With `mini`, the middleware runs Harrier for embedding and Horizon Labs’
  multilingual cross-encoder for optional reranking, both on CPU. Qdrant
  handles keyword matching with BM25.
  Collections remember the profile that created them. A reindex job carries
  them across when you switch.

## 🚀 How do I start?

Three things first: Docker with Compose 2.24.4 or newer and Python 3.10 or
newer on PATH; a Qdrant the stack can reach — a local container is enough,
or set `QDRANT_BUNDLED=true` and the stack starts one for you; and an `.env`
copied from `.env.example` and reviewed. Then one command:

    pwsh stack.ps1 up auto      # Windows (PowerShell)
    bash stack.sh up auto       # Linux / macOS

`auto` picks the hardware profile itself — GPU when one is usable, CPU
otherwise — and the first run downloads the models, so it is slower than
every run after. When it finishes, the middleware answers on
`http://127.0.0.1:6336` with the web console already on it.

For the lighter CPU-only setup, use `up cpu mini` in either command above.
Mini needs Qdrant 1.19.0 or newer. The bundled version qualifies.
The [mini walkthrough](guide/cli.html#mini) shows the first run in both shells.

`down` stops it again, `logs` follows it, `status` shows what is running —
[`cli.html`](guide/cli.html) covers the rest.

## 🖥️ How do I interact with it?

Open that address and every knob is on the page at once, so tuning a search is
editing a field and running it again — then you carry the settings that worked
into your own client.

<p align="center">
  <img src="assets/console-query.png" alt="The Smart Semantic Searcher web console running a hybrid search with reranking" width="900">
</p>

The second surface is an agent, and it needs no screen at all: with the MCP
server enabled and the skill installed, the same operations happen in
conversation. You say what you want, it picks the tool and fills in the
parameters.

<p align="center">
  <img src="assets/agent-query.png" alt="An agent running a search through the MCP server and reporting the ranked hits" width="900">
</p>

## 📚 Where do I learn more?

The `guide/` directory is a complete field guide you read in the browser —
six standalone pages that open straight from disk, no server or network
needed:

* [`getting-started.html`](guide/getting-started.html) — the first run end to
  end: the `.env`, a local or cloud Qdrant, `up auto`, connecting an agent,
  installing the skill, your first search.
* [`cli.html`](guide/cli.html) — the launcher commands: start, stop, logs,
  choosing CPU or GPU, applying settings.
* [`environment.html`](guide/environment.html) — the `.env` file explained:
  every parameter, searchable, with the values worth changing first.
* [`architecture.html`](guide/architecture.html) — how the pieces fit
  together: middleware, Smart Embedder, Qdrant, MCP and the agent skill.
* [`hybrid-search-rerank.html`](guide/hybrid-search-rerank.html) — what hybrid
  search and reranking actually do.
* [`embedding-models.html`](guide/embedding-models.html) — the models behind each
  profile — BGE for basic, Qwen + MILCO for advanced, and Harrier, Qdrant BM25
  and the Horizon Labs reranker for mini — along with their sources and why
  ColBERT stays out of the search.

## 🤝 How can I contribute?

**The project is open source under [AGPL-3.0](LICENSE) and anyone who wants to
contribute is welcome.** The licence covers the code. The name "Smart Semantic
Searcher (3S)" and its logo belong to Federico Palma and are not licensed with
it. Contributions are accepted under the terms in
[CONTRIBUTING.md](CONTRIBUTING.md). One thing is worth saying up front,
though: it was built with very heavy use of AI coding agents, and it expects
you to work the same way.

So if you find a bug or want a feature, point the coding agent you prefer at
the repository before you write anything. `AGENTS.md`, the `guide/` pages and
the MCP server's own documentation resources exist precisely so that an agent
can read this codebase and work out what is really going on — which file,
which setting, which service. Then **open an issue** with what it found: how
to reproduce it, the trail it followed, what it believes the cause to be.

That is where the conversation starts, not where it ends. How a bug should be
fixed — or whether a feature belongs in the stack at all — gets decided
afterwards, in the issue. Send a pull request only once the issue is assigned
to you: unrequested pull requests may be closed without review, however good
they are.

On our side the project keeps moving, and two directions are already set. The
first is **following Qdrant as it grows**, so that what lands upstream becomes
an option here rather than a reason to rewrite. The second is **widening the
hardware it runs on**, so that a consumer NVIDIA card is the first accelerator
it supports well rather than the only one. Anyone who wants to push in either
direction is especially welcome.

---

<p align="center">
  <strong>🔍 HAPPY SMART SEMANTIC SEARCH! 🔎</strong>
</p>

