# Experimental record

## M2 exact search and HNSW smoke comparison

On 13 December 2026, Qdrant 1.20.3 indexed 206 chunks from the six pinned upstream documents using quantized BGE-small v1.5 on CPU. The two retrieval modes used the same corpus, embedding vectors, top-10 cutoff and single-client loopback transport. The run warmed each mode for each query, then randomized query and paired-arm order using seed 42. It ran 12 smoke queries four times for 48 measurements per mode, with HNSW search `ef=64`.

| Mode | Mean warm latency | p50 | p95 | p99 | Recall@10 against exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 3.84 ms | 3.83 ms | 4.43 ms | 5.63 ms | Reference |
| HNSW | 3.85 ms | 3.70 ms | 5.35 ms | 5.65 ms | 1.00 |

Top-1 agreement was 1.00. The warmed timed operation included the client round trip, Qdrant search, payload decoding and local result ordering. Query embedding, service startup and index construction occurred outside the timed operation. The 12 distinct queries, single machine and 206 points make this a nearest-neighbor agreement and integration check. Repeated timings do not create independent relevance judgments. A production latency or quality claim needs the frozen, labelled evaluation and a larger workload.

The [recorded metrics and fingerprints](report/m2-dense-benchmark.json) include the Qdrant settings and hashes. The [quickstart](QUICKSTART.md) reproduces the run.

## M3 document retrieval development comparison

On 13 December 2026, all three modes queried the same 206 chunks in Qdrant 1.20.3 using 15 source-annotated development questions. Three questions require two labelled documents. Each single-source arm considered up to 40 chunks. Hybrid used the same limits per arm, exact dense distances, and equal RRF weights with $k=60$. All modes grouped by source document and returned up to three documents. Each query and mode was warmed once, then timed three times in seeded order for 45 measurements per mode. Timings include query embedding where applicable, Qdrant requests, and grouping or fusion. Readiness checks and indexing occurred outside the timed operation.

| Mode | Recall@3 | MRR@3 | NDCG@3 | All labelled documents in top 3 | Warm p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.000 | 1.000 | 1.000 | 15/15 | 7.02 ms |
| Exact dense | 1.000 | 1.000 | 1.000 | 15/15 | 31.11 ms |
| Hybrid RRF | 1.000 | 1.000 | 1.000 | 15/15 | 37.26 ms |

All three arms reached the scoring ceiling. The two arms that embed the query had higher measured latency. The labels cover whole documents, and passage-level support requires independent passage labels. Broader relevance differences require a larger corpus, independent review and a held-out test set. [Run summary and per-question rankings](report/m3-retrieval-comparison.json), [development labels](corpus/retrieval-development-v1.json).

## M4 matched upstream passage reranking

On 13 December 2026, the CPU MiniLM cross-encoder rescored the exact same 12 candidates returned by each first-stage arm on ten development questions. Retrieval used up to 40 initial candidates per arm over the 206-chunk upstream index. Each expected passage anchor was checked against the indexed chunks. The experiment warmed every question and mode, then ran three timed passes per question and mode using seed 42. Known-evidence Hit@5 and MRR@5 use the first measured ranking for each distinct question. Warm p95 values use 30 measurements per mode.

| First stage | Hit@5 before | Hit@5 after | MRR@5 before | MRR@5 after | Retrieval p95 | Added reranking p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact dense | 0.90 | 0.80 | 0.523 | 0.700 | 28.31 ms | 1,254.94 ms |
| Hybrid RRF | 0.90 | 0.80 | 0.595 | 0.700 | 32.92 ms | 1,262.67 ms |

Reranking promoted several labelled passages, raising reciprocal rank on this fixture while reducing top-five evidence coverage. Both modes recovered the response filtering anchor and dropped the transaction retry and rollout size anchors below the cutoff. The authored anchors cover known supporting chunks and may omit other valid evidence. The results support keeping reranking configurable and collecting independently reviewed held-out measurements before adopting it as a default. [Configuration and per-question scores](report/m4-reranking-comparison.json), [development anchors](corpus/reranking-development-v1.json).

### Single-pass answer smoke test

On the same upstream index, Qwen2.5 0.5B through llama.cpp b8500 answered a PostgreSQL Read Committed question using one reranked passage. The response resolved to section 13.2.1 of the PostgreSQL 17 manual. The local server reported 341 input tokens and 77 output tokens. With the same question, seed and model and a two-passage context, the model returned an inconsistent insufficient-evidence response and the validator abstained. The one-passage run demonstrates the end-to-end path. The two-passage run illustrates sensitivity to context and motivates broader generation evaluation. [Answer audit](report/m4-baseline-smoke.json).

## M5 routing smoke test

On 13 December 2026, the three routing modes used the same PostgreSQL Read Committed question, Qdrant corpus, exact dense settings, one-passage cap, local Qwen2.5 0.5B model and seed 42. All three returned a citation to the transaction isolation documentation. The model made one extra request to select its route.

| Routing mode | Selected route | Logical retrieval calls | Model calls | Reported input / output tokens |
| --- | --- | ---: | ---: | ---: |
| Fixed | Hybrid | 1 | 1 | 341 / 101 |
| Deterministic | Hybrid | 1 | 1 | 341 / 101 |
| Model | Dense | 1 | 2 | 464 / 107 |

The single-query run demonstrates that the modes execute distinct paths and account for routing overhead. Comparative relevance and answer-quality claims require held-out evaluation. The same report records all seven deterministic query-class paths from software fixtures, plus terminal tool-required and step-budget cases. [Workflow trace audit](report/m5-workflow-smoke.json).

## M6 fixed versus adaptive retrieval

On 13 December 2026, the two arms used the same 206-chunk Qdrant index, CPU BGE encoder, initial retrieval mode per question, filters and two-passage prompt cap. Fixed used one logical retrieval and adaptive could use up to three. Each of the six labelled questions ran once per arm for warmup and three times per arm in seeded order. There were 18 timed observations per arm. Latency covers the warm graph through fitted context and terminal handling. The model call budget was zero. Recall is the mean fraction of the preselected evidence anchors found in the actual fitted context for each question.

| Mode | Full evidence coverage | Mean part recall | Mean logical retrieval calls | Warm p50 | Warm p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0/6 | 33.3% | 1.00 | 43.50 ms | 175.18 ms |
| Adaptive | 0/6 | 25.0% | 1.17 | 45.86 ms | 109.39 ms |

Neither arm fully recovered a labelled case. The adaptive arm lost one of two anchors on the PostgreSQL snapshot and B-tree question. On the Deployment-to-Service question, the second lookup found `Accessing a Service without a selector`, while the prescribed Service anchor was in a different passage. The exact-anchor scoring therefore still credited one of two parts. These authored examples and 18 timings per arm provide limited evidence about production recall and latency. [Run configuration and per-question results](report/m6-adaptive-comparison.json), [development anchors](corpus/adaptive-retrieval-development-v1.json).

A separate live CLI run with a local model copied `.spec.selector` out of the Deployment passage and issued a second search for a Service with no `selector`. Both retrieved excerpts fit the prompt. Qwen2.5 0.5B abstained with `invalid_model_output` on both the broad Service question and a focused EndpointSlices variant. The real-index integration test independently demonstrated two-source citation resolution with a fixture generator. [Retrieval and generation audit](report/m6-bridge-smoke.json).

The M7 replay rebuilt the same 206-point index from the pinned documents. It reproduced the reported evidence coverage and retrieval call counts. Replay warm p50 was 45.79 ms fixed and 48.70 ms adaptive, across 18 observations per arm.

## M7 local MCP smoke test

On 14 December 2026, SDK 2.3.0 negotiated MCP revision `2026-07-28` with a fresh stdio subprocess per attempt. The calculator returned 14.0 in 1,858.74 ms and the standalone SQLSTATE lookup returned `deadlock_detected` in 1,790.75 ms. These one-off timings include client and server startup and serve as smoke observations.

The agent lookup returned `serialization_failure` in 1,933.08 ms of graph time with one tool attempt and zero model or retrieval calls. An input containing additional instructions failed argument validation before startup, and the zero-call graph budget stopped before tool execution. The integration tests covered missing discovery, unexpected schemas, invalid or oversized responses, a timeout, and the isolation of tool text from validated data. [MCP smoke audit](report/m7-mcp-smoke.json).

## M8 lexical calibration and grounding smoke test

On 14 December 2026, the lexical score sweep used 12 synthetic validation pairs. Each metric had three labelled positives and three labelled negatives. From the predeclared grid, the lowest threshold with zero false admissions and at least one true admission was 0.50 for relevance and 0.67 for claim support. Each threshold admitted all three positives and rejected all three negatives for its metric on this fixture. These observations describe the calibration split. They do not establish accuracy or false-admission rates on unseen requests. [Sweep and per-case scores](report/m8-grounding-calibration.json).

On a separate three-chunk Qdrant index with the real BGE encoder, the guarded CLI excluded a synthetic instruction-bearing passage. With both documentation versions present, it abstained on the conflicting duration. Filtering to version 1 returned the 30-second answer and its citation after two model-interface calls. Direct override and credential requests made zero model calls, and the one-model-call budget stopped before verification. Generation and judging used a deterministic fixture. [CLI observations](report/m8-grounding-smoke.json).

The integration suite also ran against a scripted OpenAI-compatible response adapter and real MCP subprocesses. It verified the judge request uses the same excerpts as generation and unavailable or malformed tool results abstain. A diagnostic test reversed a relation while preserving all its words. The lexical check admitted it, and a deliberately mistaken judge verdict caused the workflow to publish the claim. Judge quality, broad injection coverage and abstention trade-offs need independently reviewed evaluation.

## Planned comparisons

| Question | Status |
| --- | --- |
| Does heading-aware chunking improve passage recall at a matched context budget? | Pending labelled retrieval runs |
| Does hybrid retrieval improve exact and semantic query coverage? | All arms tied at the document-level ceiling in M3. Held-out passage-level comparisons are pending. |
| Does reranking improve ranking enough to justify additional latency? | M4 observed a trade-off in the development fixture. Held-out and end-to-end comparisons are pending. |
| Does bounded routing improve task success at matched inference ceilings? | M6 measured retrieval-stage coverage. Held-out answer quality and end-to-end comparisons are pending. |
| Do MCP tools and verification improve tool-task success and abstention quality? | M7 and M8 verified tool and grounding paths in software and service fixtures. Held-out task and judge quality comparisons are pending. |

See [EVALUATION.md](EVALUATION.md) for experimental controls and [PROGRESS.md](PROGRESS.md) for software validation.
