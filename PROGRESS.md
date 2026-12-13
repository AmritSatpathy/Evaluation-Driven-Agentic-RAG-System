# Implementation progress

## M0 — complete

The workspace and Git root are `/home/amritsat/WorkSpace/Evaluation-Driven-Agentic-RAG-System`. The initial repository was an uncommitted Python scaffold on `main`. The environment probe found WSL2 x86_64, an AMD Ryzen 7 6800HS with 8 cores and 16 logical CPUs, about 23 GiB visible RAM with 17 GiB available at inspection, system Python 3.12.3, and uv 0.13.13. The project runs under uv-managed Python 3.11.18. NVML reported that OS policy blocks GPU access and `/dev/dxg` was absent. Docker Desktop WSL integration and Ollama were unavailable inside the session.

Read the primary papers and current framework references in [RESEARCH.md](RESEARCH.md). [DESIGN.md](DESIGN.md), [EVALUATION.md](EVALUATION.md), [SECURITY.md](SECURITY.md) and [PLANS.md](PLANS.md) establish the architecture, comparison controls, risks and milestone gates. A separate uv metadata resolution on Linux x86_64 for Python 3.11–3.12 resolved LangGraph 1.3.3, Qdrant client 1.20.1, Sentence Transformers 5.7.0, MCP 2.3.0, RAGAS 0.4.4, Langfuse 5.3.0, FastAPI 0.168.0 and Uvicorn 0.56.0 together. That probe did not exercise SDK behavior or service compatibility. Dependencies for implemented functionality are pinned by the workspace `uv.lock`.

## M1 — complete and reverified

- The ingestion CLI handles UTF-8 Markdown, HTML, plain text and digital PDFs. It preserves recognized headings, preformatted code, PDF pages and normalized offsets. The four chunking strategies have configurable sizes and overlap.
- SQLite persists provenance and supports idempotent ingest, concurrent duplicate attempts, same-version updates, deletion and reindexing from normalized text. Exact-byte duplicates at distinct sources or versions remain individually addressable and are reported.
- Live ingestion verified all six documents across three domains and produced 206 chunks with the default configuration. An independent offline snapshot replay produced matching document content digests, chunk IDs and metadata. Re-ingesting those bytes reported all six as unchanged.
- M1 validation used Python 3.11.18. The 22-test CPU suite passed. Ruff checks and uv lock validation passed.
- The first live PostgreSQL check rejected divergent raw fingerprints. Response comparison isolated site asset URL changes. The final manifest pins normalized content for those pages and the catalog records the raw digest of every response.

## M2 — complete

- Added CPU BGE-small v1.5 embeddings using FastEmbed 0.9.1 and ONNX Runtime 1.32.0, with pinned model artifacts, configurable batching and query prefixes, normalization, and vector validation. The dense dependencies are optional and pinned in `uv.lock`.
- Added a persistent, versioned Qdrant dense index with exact and HNSW search, provenance filters, incremental upserts and deletion, and a readiness check against the current SQLite catalog revision. A partially written index is withheld from search until successfully synchronized. Older ingestion catalogs gain a revision table without rewriting their documents or chunks. See [ADR 0002](docs/decisions/0002-versioned-dense-index.md).
- A real Qdrant 1.20.3 server indexed all 206 chunks from six upstream documents. A repeated sync wrote zero points. The filtered search for PostgreSQL Read Committed returned its matching section first. Integration tests restarted Qdrant and verified persistence, filtering, updated content and deleted chunks.
- The seeded benchmark measured 48 warm requests per mode across 12 smoke queries and observed Recall@10 of 1.00 against exact search. Warm p95 was 4.43 ms exact and 5.35 ms HNSW. See [experiment details](EXPERIMENTS.md) and [raw summary](report/m2-dense-benchmark.json).
- The final suite on Python 3.11.18 passed all 29 tests, including both real-model and real-server integration tests. Qdrant embedded mode emitted its expected exact-only warning during a local unit test. A clean ingestion-only environment passed 24 tests with two dense test modules skipped because the optional dependencies were absent. The offline CLI quickstart, Ruff and lockfile checks passed.
- The Qdrant GNU release required a newer glibc, so verification used the checksum-verified musl release. The real server rejected a 0 KiB scan threshold. The implemented profile sets both scan and indexing thresholds to 10 KiB to exercise HNSW on the smoke corpus. CUDA and Docker remain outside the verified environment.
- Reverified during M3. The original 29 tests passed before implementation. A fresh index reproduced the 206-point corpus fingerprint and 1.00 HNSW Recall@10 against exact search on the original smoke queries.

## M3 — complete

- Added Qdrant's native BM25 over existing chunk payloads with the code tokenizer. BM25 and dense queries share filters, content and revision checks. Enabling BM25 on the existing collection keeps its vectors in place.
- Added BM25-only, dense-only and hybrid retrieval with configurable candidate limits, BM25 parameters, and RRF constant and weights. Results expose per-arm scores, ranks and contributing chunks. Chunk deduplication and document grouping use stable ID tie-breaking within the candidate pool. See [ADR 0003](docs/decisions/0003-native-bm25-and-rank-fusion.md).
- The full suite passed 39 tests, including four real-model or real-server integration tests. A clean ingestion-only environment passed 26 tests with three optional retrieval modules skipped. The native BM25 tests verified scores against a hand calculation, identifier tokenization, filtering, restart persistence and removals. Ruff and lockfile checks passed.
- The full-corpus CLI upgrade kept the 206-point M2 collection and performed zero vector writes. On the same 15 development questions, the three retrieval modes each achieved Recall@3, MRR@3, and NDCG@3 of 1.00. Warm p95 was 7.02 ms for BM25, 31.11 ms for exact dense search, and 37.26 ms for hybrid. The experiment reached the ceiling on this small document-level fixture. See [experiment details](EXPERIMENTS.md).
- Reverified during M4. The original 39 tests passed and all three retrieval modes reproduced Recall@3 of 1.00 on the prior 206-chunk snapshot.

## M4 — complete

- Added the optional CPU MiniLM cross-encoder and a single-pass RAG pipeline for BM25, dense and hybrid first-stage retrieval. The pipeline bounds evidence by passage count and UTF-8 prompt size. It resolves citation IDs to the supplied excerpts and reports reranking fallback, abstention or a generation error explicitly.
- Added deterministic mock generation and configurable Ollama and OpenAI-compatible HTTP adapters. Ollama’s API contract was tested with a simulated HTTP transport. Real loopback generation used Qwen2.5 0.5B with llama.cpp b8500. See [ADR 0004](docs/decisions/0004-single-pass-rag.md).
- The real answer CLI returned a cited PostgreSQL Read Committed answer with a one-passage context. The two-passage version abstained when the model returned an inconsistent response. See [answer audit](report/m4-baseline-smoke.json).
- The matched ten-question development benchmark measured a rise in MRR@5 and a drop in known-evidence Hit@5 for both exact dense and hybrid retrieval. Added warm p95 was about 1.26 seconds per query. Reranking remains opt-in. See [experiment details](EXPERIMENTS.md).
- All 61 tests passed on Python 3.11.18, including six real-model or real-service integration tests. The clean ingestion-only environment passed 26 tests with six optional modules skipped. Ruff and uv lock checks passed.
- Reverified during M5. The 61-test M4 suite passed, the real answer CLI reproduced the one-passage PostgreSQL answer and source citation, and a paired CPU reranking replay reproduced both arms’ reported Hit@5 and MRR@5.

## M5 — complete

- Added a typed LangGraph 1.3.3 workflow with fixed, deterministic and schema-validated model routes. Validation, route selection, retrieval, reranking, evidence presence, context construction, generation, citation checks and terminal outcomes are explicit stages.
- Added one guarded hybrid fallback after empty BM25 or dense retrieval in adaptive modes. Structured terminal decisions cover clarification, unsupported queries, and requests requiring external tools. Each response records the initial route, actual retrieval attempts, stage timings and budgets. [ADR 0005](docs/decisions/0005-bounded-langgraph-routing.md).
- Verified step, retrieval, model call, input, output and duration limits. The input charge uses a UTF-8 byte allowance and tracks actual token reports separately. The graph stops waiting at the monotonic deadline, while an in-flight synchronous adapter can finish after the result returns.
- Real local CPU generation answered the same PostgreSQL question in all three modes. Fixed and deterministic used hybrid. The local model chose dense and used two model calls, compared with one for each other mode. Fixture traces cover all seven route classes. [Workflow smoke results](report/m5-workflow-smoke.json).
- All 105 tests passed, including seven real-model or real-service integration tests. The clean ingestion-only environment passed 26 tests with eight optional modules skipped. Ruff and uv lock checks passed.
- Reverified during M6. The original 105 tests passed, including the real routing test. The local CLI reproduced the model-selected dense route and cited PostgreSQL answer with two model calls.

## M6 — complete

- Added opt-in query expansion, two-clause decomposition and an evidence-derived second hop. The planner preserves the original question for generation, copies a bridge identifier from the first passage and keeps the original filters and workflow budgets. Pooled rankings use reciprocal rank fusion with chunk deduplication. Fixed routing continues to retrieve once. [ADR 0006](docs/decisions/0006-adaptive-retrieval.md).
- Multipart coverage is checked in the fitted prompt, and an accepted answer must cite evidence for both parts. On the pinned upstream index, the live path learned `.spec.selector` from Deployment documentation and found a supporting Service passage with the derived query. The real Qwen2.5 0.5B runs abstained with `invalid_model_output`. A separate real-Qdrant integration test verified two-source citation handling with a fixture generator and abstention under a one-passage cap. [Live bridge audit](report/m6-bridge-smoke.json).
- On six development cases, neither arm fully covered any question under the exact evidence anchors. Mean part recall was 33.3% for fixed and 25.0% for adaptive. Mean logical retrieval calls were 1.00 and 1.17, and warm p50 was 43.50 ms and 45.86 ms, respectively. Adaptive retrieval remains opt-in. [Method and results](EXPERIMENTS.md), [paired comparison](report/m6-adaptive-comparison.json).
- The full suite passed all 120 tests on Python 3.11.18, including eight real-model or real-service integration tests. There was one expected warning from embedded Qdrant's exact-only search. The ingestion-only suite passed 26 tests with ten optional modules skipped. Ruff and uv lock checks passed. All verification ran on CPU.
- Reverified during M7. The M6 unit tests and real Qdrant/BGE two-source test passed. A fresh six-document, 206-chunk index matched the previous corpus fingerprint and reproduced the six-case benchmark's exact-anchor recall and logical call counts. [Replay results](EXPERIMENTS.md#m6-fixed-versus-adaptive-retrieval).

## M7 — complete

- Added the official MCP Python SDK 2.3.0 over stdio with two allowlisted, read-only tools. The bounded calculator interprets a restricted arithmetic AST. The SQLSTATE lookup uses a parameterized query over a curated five-row PostgreSQL 17 SQLite table. [ADR 0007](docs/decisions/0007-controlled-local-mcp.md).
- Added the standalone `rag tool` command and opt-in `rag agent --mcp-tools` route. The runtime validates explicit requests locally, caps call count and duration, checks response size and schema, and discards free-text tool output. Tool results record source, protocol version, a validated data digest, response bytes and elapsed time.
- The CLI returned `14.0` for the calculator and resolved `40P01` to `deadlock_detected`. The graph resolved `40001` to `serialization_failure` with one MCP attempt and zero retrieval or model calls. A zero-tool budget abstained before starting a subprocess. [Smoke results](report/m7-mcp-smoke.json).
- The CPU suite passed 153 tests, including 11 real MCP integration tests, with three old reranker or generation tests skipped because their assets were absent. Embedded Qdrant emitted one expected exact-search warning. The clean ingestion-only suite passed 26 tests with 12 optional modules skipped. The standalone calculator also passed in a separate tools-only environment. Ruff, uv lock validation and report integrity checks passed.
- The NVIDIA driver probe outside the managed sandbox reported an RTX 3050 Ti Laptop GPU with 4 GiB VRAM and driver 610.88 on 14 December 2026. M7 verification ran on CPU.
- Reverified during M8. All 11 real MCP tests passed in the M7 regression run. The previous suite recorded 153 passed and three model-asset skips.

## M8 — complete

- Added opt-in `--verify-evidence` to the agent. It screens requests, retrieved passages and generated claims, checks citation IDs and per-clause coverage against fitted excerpts, and renders only cited claims that pass verification. Local checks catch unsupported literals and simple numeric or polarity conflicts, including disagreement in uncited fitted passages. [ADR 0008](docs/decisions/0008-claim-evidence-verification.md).
- A second structured call checks each claim and answer completeness using the same excerpts. The graph enforces request budgets across both calls and abstains when evidence, verification or authorized tools are unavailable. Calibration froze 0.50 relevance and 0.67 claim support from 12 labelled validation pairs. [Calibration results](report/m8-grounding-calibration.json).
- A real Qdrant/BGE smoke run with deterministic generation and judging resolved the version-pinned worker lease, rejected the conflicting versions, discarded injected evidence and exercised pre-model and verification-budget abstention. A diagnostic test showed a mistaken judge can approve a reversed relation when the lexical overlap is high. Real language-model judge accuracy remains unmeasured. [Smoke results](report/m8-grounding-smoke.json), [method and limitations](EXPERIMENTS.md#m8-lexical-calibration-and-grounding-smoke-test).
- On CPU, 194 tests passed, including 19 service integration tests, with three legacy reranking and generation cases skipped for missing assets and one expected embedded Qdrant warning. The clean ingestion-only environment passed 26 tests with 14 optional modules skipped. Ruff, lockfile and reproducibility checks passed.

## Remaining milestones

M9 starts the evaluation dataset and metrics. M10–M13 cover telemetry and cost, serving, benchmarks and ablations, and the technical audit. See [milestone gates](PLANS.md).
