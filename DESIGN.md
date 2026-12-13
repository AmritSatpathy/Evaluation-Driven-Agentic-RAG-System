# System design

The project tests whether bounded adaptive retrieval improves grounded technical question answering within a latency and token budget. The implementation includes corpus ingestion, local chunk storage, lexical, dense and hybrid search, the single-pass RAG baseline, bounded LangGraph routing, adaptive retrieval, controlled local MCP tools and opt-in evidence verification. Full evaluation and serving remain planned.

```mermaid
flowchart LR
    S[Approved files and manifest] --> P[Format parsers]
    P --> C[Chunking]
    C --> DB[(SQLite corpus catalog)]
    DB --> Q[(Qdrant dense vectors and scored text index)]
    CLI[Retrieval CLI] --> Q
    Q --> R[RRF]
    AG[Agent CLI] --> G[LangGraph route and QA]
    API[FastAPI] -.-> G
    G --> Q
    R --> RR[Optional cross-encoder]
    RR --> B[Single-pass context and generation]
    B --> CITE[Resolve supplied citation IDs]
    RR -.-> G
    G --> T[Allowlisted MCP server]
    T --> O[Answer or abstention]
    G --> A[Evidence context and generator]
    A --> V[Citation and claim checks]
    V --> O[Answer or abstention]
    G -.-> L[Local telemetry and Langfuse]
    O -.-> E[Offline evaluation]
    E -.-> L
```

## M1 ingestion

The CLI and Python service accept UTF-8 Markdown, HTML, text and digital PDFs. Markdown token maps identify heading and preformatted spans. HTML prefers the content container and strips common navigation, scripts and hidden elements. It preserves inline text and preformatted blocks and flattens simple table cells. PDF extraction preserves original page numbers. Technical API references use the same format-specific parsers. The manifest supplies version, title, domain, license URL and a SHA-256 pin. PostgreSQL uses the digest of normalized sections because equivalent responses have different site chrome. The catalog records both raw and normalized digests for every source. Parsed headings and PDF titles are available when authors provided them. Ingestion timestamps are UTC.

Offsets are zero-based Unicode character ranges in the joined normalized document, with an exclusive end. Each section is separated by two newlines. These coordinates make citations and later re-chunking auditable. Raw PDF bytes and HTML coordinates cannot be reconstructed from offsets. A chunk records a document/parent ID, title, source, version, original PDF page when available, and the heading at its first content character. Fixed, recursive and token strategies may cross headings on the same page. Heading-aware chunking groups by heading and applies paragraph, line and whitespace boundary preferences within the size window. Fixed and recursive sizes count Unicode characters. Token-aware mode counts words and punctuation as lexical units. Downstream model token counts and truncation must be measured using that model's tokenizer.

Recognized Markdown and HTML preformatted spans remain whole, so the configured size and overlap can be exceeded or reduced at structural boundaries. Oversize chunks are flagged. Parent metadata currently points to the document. A parent/child retrieval experiment requires evidence that passage ranking plus parent context improves the chosen metrics. See [ADR 0001](docs/decisions/0001-ingestion-catalog.md).

SQLite stores a normalized document and its chunks in one transaction. Document IDs use source identity and declared version. Local sources use canonical absolute paths, so moving a file creates a new identity. Chunk IDs use the document ID, chunking config, normalized offsets and text. Replaying the same input preserves the timestamp and chunk IDs. Same-source edits update that source/version and replace stale chunks atomically. A new declared version remains independently addressable. Identical bytes under distinct sources or versions are reported as duplicates and retained for source attribution. Retrieval and benchmarks will group mirrors according to the frozen corpus, so repeated content cannot inflate relevance coverage. Reindex operates from persisted normalized sections. Preserve the raw snapshot externally to rerun parsing. Deletion cascades to chunks.

Known limits include scanned, encrypted, multi-column and unusually complex PDFs, OCR, semantic table reconstruction, rendered JavaScript, site-specific Markdown includes and Hugo shortcodes, and presentation-level math. UTF-8 is the supported text encoding. Whole-block protection applies to recognized code spans. Chunk size is a soft extraction target and a separate model-context limit will be required. [pypdf extraction limits](https://pypdf.readthedocs.io/en/stable/user/extract-text.html).

## M2 dense retrieval

The dense adapter exposes a typed embedding provider contract for batch document and single-query vectors. The default uses a pinned BGE-small ONNX artifact offline through FastEmbed and CPU ONNX Runtime. It applies a configurable query instruction and normalizes vectors for the default cosine profile. The dimensionality is obtained from the selected provider and verified for each vector. A changed model, artifact, metric, prefix or inference implementation gets a separate collection.

Qdrant stores each chunk as a point in a named dense vector index. SQLite assigns the catalog a stable ID and tracks its current revision. Each sync compares the catalog's chunk payload hashes with remote points, commits only added or changed points, removes stale points, and records the content fingerprint and committed revision. An interrupted sync remains unavailable to queries while the next sync resumes from accepted batches. The search CLI can filter by source, domain, version, page and document ID, and returns the source chunk and its score. Catalog changes require an explicit index sync. [ADR 0002](docs/decisions/0002-versioned-dense-index.md).

## M3 lexical and hybrid retrieval

Qdrant 1.20 scores BM25 queries directly over the existing `text` payload. The text index uses the code tokenizer and lowercasing. All retrieval modes use the same chunk UUIDs and metadata filters. Enabling BM25 on an existing dense collection adds a payload index and leaves eligible vectors in place. Every later point upsert or deletion updates the lexical and dense views through Qdrant. Catalog revision checks apply to all modes.

Hybrid queries retrieve independent BM25 and dense candidate lists and combine their ordinal ranks with weighted or unweighted RRF. Within each candidate list, chunk-score ties use the chunk ID. Fusion deduplicates per list and uses the chunk ID or document ID to break ties. Optional document grouping keeps the highest-ranked passage per source document in each arm before fusion. Results retain each arm's raw score, rank and contributing chunk ID. See [ADR 0003](docs/decisions/0003-native-bm25-and-rank-fusion.md).

## M4 reranking and baseline RAG

The single-pass CLI uses passage-level retrieval and can score the shortlist with the pinned CPU MiniLM cross-encoder. It records the retrieval order, cross-encoder scores and added latency. With no reranker or after a recoverable inference failure, context selection uses the first-stage order. The app constructs a bounded evidence prompt with explicit source IDs and optionally clips a final passage along Unicode character boundaries.

Ollama and OpenAI-compatible adapters request structured JSON. The deterministic fixture provider supports offline software tests. The baseline returns a typed answer with either resolved excerpts, an abstention reason, or a provider error, plus stage measurements and available provider usage counts. The first-stage and reranking benchmark reuses the same retrieved candidate sets for the before and after arms. [ADR 0004](docs/decisions/0004-single-pass-rag.md).

## M5 bounded LangGraph workflow

The graph uses the existing retrieval, generation and citation implementations as discrete nodes. A typed decision carries the initial route, classification, decision source and optional fallback reason. A graph result includes the actual retrieval routes and per-node timings. The fixed strategy supports controlled comparisons, the deterministic strategy routes using inspectable rules, and the model strategy validates a single schema-constrained decision before scheduling work. Invalid model decisions fall back to the deterministic policy.

```mermaid
flowchart TD
    I[Validate input] --> C[Classify query]
    C --> R[Select route]
    R -->|Searchable| S[Retrieve]
    R -->|Clarification or unsupported or tools needed| X[Abstain]
    S --> K[Optional rerank]
    K --> E[Assess evidence presence]
    E -->|Empty BM25 or dense and budget available| S
    E -->|Empty other route or budget exhausted| X
    E -->|Passages present| P[Build context]
    P --> G[Generate]
    G --> V[Verify citations]
    V -->|Valid answer| O[Validate output]
    V -->|Invalid or insufficient evidence| X
```

Graph steps, logical retrieval and model calls, input budget, output token reservations, and duration have independent limits. Budget exhaustion at any stage yields a terminal result. The trace separates prompt reservation estimates from provider-reported tokens. See [ADR 0005](docs/decisions/0005-bounded-langgraph-routing.md).

## M6 adaptive retrieval

Enable the adaptive planner explicitly. It expands an allowlist of acronyms when a first search lacks support, decomposes explicit two-part questions, and can copy an inline identifier from the first passage into a dependent follow-up. Independent clauses draw from the original search first. A dependent follow-up must return evidence from another source. Every search inherits the original metadata filters and consumes the existing request budget.

```mermaid
flowchart LR
    Q[Dependent question] --> S[Search first clause]
    S --> B[Copy a supporting identifier]
    B --> H[Search second clause with that identifier]
    H --> F[Merge and deduplicate chunks]
    F --> G[Check both clauses in fitted context and citations]
```

Merge retrieved chunks by stable ID with RRF. Evaluate lexical coverage before optional reranking, prioritize the supporting passages for each clause in the fitted context, and recheck the excerpts after truncation. Compound and bridge answers must cite passages covering both parts under the same lexical rule. The typed result records the query plan, attempted subqueries, bridge identifier and its provenance, coverage and fitted-context offsets. [ADR 0006](docs/decisions/0006-adaptive-retrieval.md).

## M7 controlled MCP execution

The `tools` extra enables an official SDK subprocess client and server over stdio. A standalone operator command runs either tool directly. In the agent, `--mcp-tools` allows explicit `calculate EXPRESSION` and `lookup sqlstate CODE` requests. A runtime policy grants a single tool attempt and routes it through discovery and the local schema checks. Tool output fills a distinct result field with a source identifier, protocol version, SHA-256 of canonical validated data, response bytes and elapsed time.

```mermaid
flowchart LR
    Q[Explicit tool request] --> P[Local authorization and call budget]
    P --> C[MCP stdio client]
    C --> D[Discover approved capability]
    D --> S[Calculator or SQLite lookup]
    S --> V[Size and result contract checks]
    V --> O[Typed tool answer or abstention]
```

The lookup uses a versioned, five-row PostgreSQL 17 SQLSTATE subset and a parameterized, read-only SQLite query. Arithmetic interprets a bounded AST using floating-point numbers. The workflow renders successful tool answers from validated fields and exposes provenance in the tool result. General tool planning and mixed tool-and-document synthesis remain planned. [ADR 0007](docs/decisions/0007-controlled-local-mcp.md).

## M8 guarded document answers

Enable `--verify-evidence` for the guarded graph. Screen input before classification. Exclude suspicious retrieved chunks before adaptive planning or reranking can use them. Measure query coverage in the fitted prompt per clause and require appropriate cited passages. The generator returns individual claims with citation IDs. The runtime resolves those IDs to the original metadata and actual excerpts and renders only the checked claims. Each declared citation must pass the local support check.

```mermaid
flowchart LR
    I[Screen input and retrieved text] --> C[Fit context and check relevance]
    C --> G[Generate claims with citation IDs]
    G --> L[Resolve IDs and check literals and conflicts]
    L --> J[Judge completeness and support from the fitted context]
    J --> A[Render checked claims or abstain]
```

Local checks compare lexical overlap, numeric and quoted literals, and simple numeric or negation conflicts. A separate structured verification call receives the question, draft claims and the same fitted excerpts. It returns a support verdict for each claim and a completeness decision for the answer. Generation and verification share the request's model, token, step and duration budgets. The default deterministic route can use two model calls, and model routing can use three. [ADR 0008](docs/decisions/0008-claim-evidence-verification.md).

## Planned execution

M9–M13 benchmark and serve the same pipeline. Record redacted telemetry and cost metadata in sampled Langfuse traces and local structured logs. FastAPI will control request admission, timeouts and admin access, and use a verified terminal status for streaming. [Security model](SECURITY.md), [benchmark protocol](EVALUATION.md), [milestone gates](PLANS.md).

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/evaluation_driven_agentic_rag_system/ingestion/` | Parser, source policies, chunk generator and SQLite catalog |
| `src/evaluation_driven_agentic_rag_system/cli.py` | Local ingestion, inspection, reindexing, deletion and retrieval commands |
| `src/evaluation_driven_agentic_rag_system/retrieval/` | CPU embedding provider, Qdrant dense and BM25 queries, RRF, filters and comparative benchmarks |
| `corpus/`, `tests/fixtures/` | Upstream manifest and small, synthetic offline fixtures |
| `tests/` | Unit and integration tests |
| `src/evaluation_driven_agentic_rag_system/generation/` | Baseline, prompts and citations, chat adapters, claim verification, content screening and calibration |
| `src/evaluation_driven_agentic_rag_system/workflow/` | Typed LangGraph state, routing, adaptive retrieval, request budgets and stage trace |
| `src/evaluation_driven_agentic_rag_system/tools/` | Local MCP transport, typed contracts, tool policy, calculator and SQLite lookup |
| Planned `evaluation/`, `observability/`, `api/` under the package | Metrics and run manifests, traces and accounting, HTTP boundary |
| `docs/decisions/`, `docs/learning/`, `report/` | Decisions, technical notes and report |
