# Evaluation-Driven Agentic RAG System

A CPU-first retrieval-augmented generation system for versioned technical documentation. It combines lexical and semantic search, optional reranking, bounded adaptive retrieval, and two read-only MCP tools. The evaluation harness compares these choices under shared inference limits and records both successful and failed outcomes.

**[Interactive Project Showcase](https://satpathy-amrit.vercel.app/projects/agentic-rag)**

The showcase lets you replay recorded queries and workflow traces, inspect retrieval and evaluation results, and experiment with BM25 scoring and chunking in the browser. The browser computes BM25 and chunking locally. Its chat interface replays recorded outputs from earlier runs. The public site is served from the separate portfolio site. Its static source, exports, and maintenance tools are preserved in the local `showcase/` directory.

## Problem and architecture

A developer asking about a PostgreSQL version, Kubernetes selector, or FastAPI response rule needs the relevant passage and its provenance. Lexical search helps with exact identifiers, dense search helps with paraphrases, and generation still needs enough evidence to justify an answer. This project asks whether bounded adaptation improves task success enough to justify its additional retrieval, inference and verification work.

```mermaid
flowchart LR
    A[Approved sources or local fixture] --> B[Parse and chunk]
    B --> C[(SQLite corpus and revisions)]
    C --> D[(Qdrant dense vectors and native BM25)]
    E[CLI or local FastAPI] --> F[Single-pass RAG or bounded LangGraph]
    F --> D
    D --> G[Rank fusion and optional MiniLM]
    G --> H[Fit evidence and call chat provider]
    H --> I[Resolve citations and optional claim checks]
    F --> J[Allowlisted local MCP over stdio]
    I --> K[Answer or abstention]
    J --> K
    K --> L[Redacted spans and usage]
    K --> M[Offline evaluation and human review]
```

- **Ingestion and index freshness.** Markdown, HTML, UTF-8 text and digital PDFs produce normalized sections with character offsets and provenance. Fixed, recursive, heading and lexical-token chunking preserve recognized code spans. Stable IDs and SQLite transactions support idempotent updates, deletion and reindexing. Qdrant is derived from the catalog. An incomplete sync or mismatched revision makes retrieval unavailable until it is repaired.
- **Ranking.** Native Qdrant BM25 uses a lowercased code tokenizer, term saturation \(k_1=1.2\) and length normalization \(b=0.75\). Quantized BGE-small produces normalized dense vectors on CPU. Hybrid search combines one-based ranks with reciprocal rank fusion \(s(x)=\sum_i w_i/(k+r_i(x))\), where \(k=60\) by default. This supports fusion without calibrating lexical and cosine scores to a common scale. MiniLM scores only shortlisted query–passage pairs. Its cost grows with the number and length of pairs, and a candidate missing from the shortlist cannot be recovered by reranking.
- **Bounded inference.** A fixed pipeline provides a single-pass control. Deterministic and structured model routing can choose lexical, dense or hybrid retrieval. Optional adaptation expands known acronyms, decomposes simple two-part requests and can copy a literal identifier from evidence into a dependent lookup. The workflow tracks time, steps, retrieval, model and tool calls, and input/output limits. It fits actual serialized evidence bytes, resolves citation IDs against the supplied excerpts and can abstain. Optional claim verification uses local relevance and literal checks plus a second structured model call.
- **Controlled tools and serving.** The official MCP Python SDK negotiates a local stdio session for a bounded calculator and a curated PostgreSQL SQLSTATE lookup. Local authorization, strict schemas and budgets govern execution. FastAPI provides synchronous queries, SSE acceptance and terminal events, authenticated document administration, health/readiness and Prometheus metrics. The default HTTP engine enables a subset of the CLI and experimental workflow features.
- **Evaluation and telemetry.** Deterministic retrieval and task metrics complement RAGAS and blind human review. The application can export allowlisted request spans through OTLP to Langfuse, record provider usage and cost estimates, and attach an offline score to a verified trace. The served payload and redacted telemetry have distinct data boundaries.

**Stack.** Python and uv, SQLite, Beautiful Soup, markdown-it-py and pypdf, FastEmbed/ONNX Runtime, Qdrant, LangGraph, the MCP SDK, Ollama or an OpenAI-compatible endpoint, RAGAS, Langfuse, FastAPI/Uvicorn, Prometheus and Docker Compose. Tests use pytest. The showcase uses static HTML, CSS and JavaScript ES modules.

## Corpus and evaluation protocol

The [source manifest](corpus/sources.json) pins six upstream pages across FastAPI 0.115.12, PostgreSQL 17 and Kubernetes 1.34. Two PostgreSQL pages use normalized-content pins because their raw HTML can vary. The catalog records both raw and normalized hashes, source/version, and excerpt offsets. Upstream snapshots, local catalogs, checkpoint files and private reviews stay under ignored `data/`. The [corpus guide](corpus/README.md) records licensing, attribution and fixture coverage.

The [frozen evaluation manifest](corpus/evaluation-v1/manifest.json) has 40 development, 20 validation and 20 held-out cases. The loader checks split hashes, families, near duplicates and reused evidence anchors. The pilot selected chunking, shortlist and context budget on validation. It chose 1,200-character heading chunks with overlap 80, shortlist 16 and four fitted excerpts, with **0.90 known fitted-context recall across 15 labelled validation cases**. The test run reused those settings, the pinned SmolLM2 135M CPU checkpoint, seed 42 and shared ceilings. Six configurations and three component-removal arms ran the same cases in paired order. There were 360 warm requests and nine model-reset requests. Only five of the nine reset requests reached the model. Qdrant and other caches stayed warm.

Retrieval metrics distinguish passages, documents and fitted evidence. Known-anchor recall counts the fraction of annotated supporting excerpts recovered. Task success requires verifiable cited answers, appropriate abstention, or exact tool matches as applicable. A document answer in the primary comparison also needs independent faithfulness and correctness ratings. Paired intervals resample evidence families after averaging repeats within each case. Missing judge scores and zero answer coverage are reported explicitly. [Published freeze](report/m12-pilot-freeze.json) · [Validation grid](report/m12-validation.svg) · [Complete benchmark record](report/m12-benchmark-pilot.json)

## Results

**Held-out CPU pilot.** Each row has 40 warm requests over the same 20 test cases. Hardware was one WSL2 host with an AMD Ryzen 7 6800HS, using Qdrant 1.20.3 and Ollama 0.40.22. Fitted-context recall averages the 15 evidence-labelled test cases.

| Arm | Configuration | Known fitted-context recall | Warm p95 |
| --- | --- | ---: | ---: |
| A | Native BM25 | 0.733 | 5.88 s |
| B | Exact BGE-small dense | 0.733 | 5.77 s |
| C | Fixed hybrid RRF | 0.867 | 4.46 s |
| D | Fixed hybrid + MiniLM | 0.733 | 6.91 s |
| E | Adaptive routing and retrieval | 0.800 | 4.02 s |
| F | E + MCP and evidence verification | 0.800 | 5.71 s |

![Paired pilot coverage and latency trade-offs](report/m12-tradeoffs.svg)

- **Document tasks.** An independent reviewer approved 19 test labels, including 17 document tasks. D succeeded on **0/17** and E on **1/17** through a correct abstention. The paired difference was **+5.9 percentage points** with a 95% family-bootstrap interval from 0.0 to 17.6 points. Every arm produced zero document answers. E reached generation on 30/40 warm requests and D on 38/40, which matters when interpreting latency. [Reviewed results](report/m12-benchmark-pilot.json)
- **Tool and guard outcomes.** F solved **2/2** approved tool tasks and E solved **0/2**. F refused the one adversarial case before model use in both warm repeats. The no-guardrails ablation reached generation on that case. The cohort is too small for general safety or tool-accuracy claims. [Ablations and category results](report/m12-benchmark-pilot.json)
- **Reranking and adaptation.** On ten development questions, MiniLM raised dense MRR@5 from **0.523 to 0.700** and hybrid MRR@5 from **0.595 to 0.700**. Hit@5 fell from **0.90 to 0.80** in both arms and added p95 was about **1.25–1.26 s**. A separate six-question adaptation study without generation recovered **0.250** known part recall versus **0.333** for fixed retrieval. [Reranking evidence](report/m4-reranking-comparison.json) · [Adaptive evidence](report/m6-adaptive-comparison.json)
- **Evaluator limits.** On six independently rated development answers, RAGAS scored faithfulness on **4/6** and factual correctness on **0/6**. Available automated faithfulness scores averaged **0.667 below** human ratings. On the held-out diagnostic, context recall was scorable for two matched D/E cases per arm, while the answer metrics lacked response text. [Development review](report/m9-development-evaluation.json) · [Held-out diagnostic](report/m12-benchmark-pilot.json)
- **Integration and replay.** A live Langfuse test matched **16 observations** and read back an attached RAGAS score. A fresh clean-checkout replay matched the original first warm repeat on terminal status, reason and fitted recall across **180 requests**, and executed nine model-reset requests. It used its own latency measurements. The reported **$0 local token API estimate** excludes machine and energy costs. [Trace evidence](report/m10-observability-smoke.json) · [Clean replay](report/m13-reproduction.json)

The development fixture uses deterministic model responses when configured with `--provider mock`. The held-out pilot, real serving checks and Langfuse score round trip used local model inference. [Evidence and reproduction runbook](REPRODUCIBILITY.md)

## Installation and quick start

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). The base profile includes ingestion, frozen dataset checks and the public benchmark audit. Run from the repository root.

```bash
uv sync --locked
uv run --no-sync rag --db data/fixture.sqlite ingest tests/fixtures/service.md --version fixture
uv run --no-sync rag --db data/fixture.sqlite list
uv run --no-sync rag eval-dataset corpus/evaluation-v1/manifest.json
uv run --no-sync rag audit-benchmark corpus/evaluation-v1/manifest.json
```

### Retrieve and answer

Use Linux x86-64 or WSL for the pinned CPU model setup. These commands install the benchmark and serving extras and download the BGE-small export. Use separate terminals or start the specified Qdrant service with Compose. The [reproducibility runbook](REPRODUCIBILITY.md#pinned-assets) includes the standalone Qdrant alternative, MiniLM and the pinned local generator/evaluator.

```bash
uv sync --locked --extra benchmark --extra serve
HF_HUB_DISABLE_XET=1 uv run --no-sync hf download \
  Qdrant/bge-small-en-v1.5-onnx-Q model_optimized.onnx config.json tokenizer.json \
  tokenizer_config.json special_tokens_map.json \
  --revision aa8f8b060edb00e03bfdd08813a2949946c8ba55 --local-dir data/bge-small
docker compose up -d --wait qdrant
uv run --no-sync rag --db data/fixture.sqlite retrieval-index --model-dir data/bge-small
uv run --no-sync rag --db data/fixture.sqlite retrieval-search \
  --model-dir data/bge-small --mode hybrid --exact 'What is the Quartz status endpoint?'
uv run --no-sync rag --db data/fixture.sqlite agent \
  --model-dir data/bge-small --provider mock 'What is the Quartz status endpoint?'
uv run --no-sync rag tool 'calculate 2 + 2 * 6'
```

To reconstruct the six-source evaluation catalog, fetch and pin the upstream responses, then reuse the snapshot on subsequent runs. If an upstream source no longer matches, use its original snapshot. Preserve the published manifest.

```bash
uv run --no-sync rag --db data/corpus.sqlite ingest-corpus \
  corpus/sources.json --save-snapshot data/snapshots
uv run --no-sync rag --db data/corpus.sqlite retrieval-index --model-dir data/bge-small
uv run --no-sync rag --db data/corpus.sqlite eval-retrieval \
  corpus/evaluation-v1/manifest.json --model-dir data/bge-small \
  --split development --candidates 40 --shortlist 12 --cutoff 5 --seed 42
```

For local inference, start a configured Ollama endpoint with its model loaded, then use `rag answer` or `rag agent` with `--provider ollama --generation-model NAME`. A compatible llama.cpp endpoint can instead use `--provider openai-compatible --generation-url http://127.0.0.1:8080/v1`. For the local API, bootstrap the Ollama model, set `RAG_SERVE_MODEL`, create the serving data directory and start Compose. The full published Ollama image is outside the tested packaging scope. [Model setup, serving commands and HTTP examples](REPRODUCIBILITY.md#local-http-serving)

### Reproduce the pilot

The public audit above checks the archived freeze and provenance without running models. Full archived recomputation requires the private requests, answer artifacts and reviews. A fresh replay requires the model and snapshot assets from the runbook, dedicated Qdrant and Ollama, a new output directory and reviewed labels. The command below uses one warm repeat to match the clean replay. Use two to match the original pilot workload.

```bash
uv run --no-sync rag eval-benchmark corpus/evaluation-v1/manifest.json \
  --snapshot-dir data/snapshots --model-dir data/bge-small --reranker-dir data/minilm \
  --qdrant-url http://127.0.0.1:6333 --ollama-url http://127.0.0.1:11434 \
  --generation-model smollm2-m11:latest --label-review data/benchmark/labels.json \
  --output-dir data/benchmark/replay --seed 42 --warm-repeats 1 --cold-cases 1 --plot
```

The [runbook](REPRODUCIBILITY.md#held-out-benchmarks-and-ablations) covers label packets, blind review, and archived verification. It also describes [RAGAS scoring](REPRODUCIBILITY.md#offline-evaluation-and-human-review) and [Langfuse score read-back](REPRODUCIBILITY.md#request-traces-and-score-read-back). Model-reset trials unload the selected Ollama model. Use a dedicated instance.

## Testing

```bash
uv sync --locked
uv run --no-sync pytest -ra
uv sync --locked --extra benchmark --extra serve
uv run --no-sync pytest -ra
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv lock --check
```

Service tests explicitly skip when pinned models or endpoints are unavailable. The [integration test matrix](REPRODUCIBILITY.md#local-service-suite) lists the environment needed for real Qdrant, Compose/Ollama, llama.cpp and Langfuse. In the historical CPU audit, 237 tests passed and two legacy Qwen-backed tests skipped. [Audit record](report/m13-reproduction.json)

For the static showcase source in the local workspace, no build or npm install is required. Preview with `python3 -m http.server 8080 --bind 127.0.0.1 --directory showcase`. Validate the bundled data and modules with:

```bash
python3 showcase/tools/validate_data.py
python3 showcase/tools/provenance_check.py
node showcase/tools/test_bm25.mjs
node showcase/tools/test_views.mjs
(cd showcase && npm run check)
```

## Layout

```text
src/evaluation_driven_agentic_rag_system/  # ingestion, retrieval, generation, workflow, tools, evaluation and HTTP
tests/                                   # unit tests, service tests and synthetic fixtures
corpus/                                  # source pins, frozen evaluation splits and attribution
report/                                  # benchmark JSON, reproducibility evidence and figures
showcase/                                # local static showcase, export tools and fixtures
Dockerfile, compose.yaml                 # local serving and service dependencies
pyproject.toml, uv.lock, .python-version # package, pinned dependencies and Python selection
REPRODUCIBILITY.md, SECURITY.md         # operational runbook and trust boundaries
```

## Limitations

The pilot covers six technical documents, 20 test questions, and one CPU host. The local generation checkpoint could not produce a valid document answer in the pilot. More independent labels, a stronger generator and evaluator, and quality-matched latency comparisons are needed. Digital PDF extraction covers embedded text without OCR or general layout and table reconstruction. The optional evidence policy can miss semantic reversals and adversarial instructions. A valid citation ID establishes provenance, while entailment still needs an evidence check. The local deployment assumes one API worker and a trusted operator. It has no verified enterprise tenancy, production scaling, token streaming, hosted billing or CUDA performance. [Security and data handling](SECURITY.md)

## References

- Retrieval and ranking. [RAG](https://arxiv.org/abs/2005.11401), [DPR](https://arxiv.org/abs/2004.04906), [Sentence-BERT](https://arxiv.org/abs/1908.10084), [BM25 and Beyond](https://doi.org/10.1561/1500000019), [HNSW](https://arxiv.org/abs/1603.09320), [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114), [ColBERT](https://arxiv.org/abs/2004.12832).
- Adaptive and evaluation research. [ReAct](https://arxiv.org/abs/2210.03629), [Self-RAG](https://arxiv.org/abs/2310.11511), [Corrective RAG](https://arxiv.org/abs/2401.15884), [RAGAS](https://arxiv.org/abs/2309.15217).
- Implementation interfaces. [Qdrant indexing](https://qdrant.tech/documentation/manage-data/indexing/), [LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api), [MCP](https://modelcontextprotocol.io/specification/2026-07-28), [Langfuse](https://langfuse.com/docs/observability/overview), [FastAPI](https://fastapi.tiangolo.com/), [Ollama](https://docs.ollama.com/).
- Third-party documentation uses the licenses identified in the [source manifest](corpus/sources.json) and [corpus attribution](corpus/README.md). Model artifacts are downloaded separately from their pinned upstream repositories.
