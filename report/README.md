# Technical report artifacts

- [M2 dense retrieval smoke benchmark](m2-dense-benchmark.json) records exact/HNSW agreement and measured warm latency on the six-document corpus. See [method and interpretation](../EXPERIMENTS.md).
- [M3 retrieval comparison](m3-retrieval-comparison.json) records the matched BM25, dense and hybrid development run with query-level rankings. See [method and interpretation](../EXPERIMENTS.md).
- [M4 reranking comparison](m4-reranking-comparison.json) records paired results before and after CPU MiniLM scoring. See [method and interpretation](../EXPERIMENTS.md).
- [M4 answer smoke test](m4-baseline-smoke.json) records the real local-model outcome, a resolved source citation, and an abstention observed with a larger context.
- [M5 workflow smoke test](m5-workflow-smoke.json) records fixed, deterministic and model-selected routes using the same local question, along with fixture paths and budget exits.
- [M6 adaptive comparison](m6-adaptive-comparison.json) records exact-anchor coverage, retrieval calls and warm graph timings for six paired questions. [Method and interpretation](../EXPERIMENTS.md).
- [M6 bridge smoke test](m6-bridge-smoke.json) records the live evidence-derived search and local-model abstentions.
- [M7 MCP smoke test](m7-mcp-smoke.json) records real stdio tool calls, validated results, provenance, graph usage and the zero-call budget outcome. [Method and interpretation](../EXPERIMENTS.md#m7-local-mcp-smoke-test).
- [M8 lexical calibration](m8-grounding-calibration.json) records the validation fixture digest, scores and threshold grid. [M8 live-index smoke test](m8-grounding-smoke.json) records guarded CLI outcomes using real Qdrant, a pinned CPU encoder and a deterministic fixture generator.

The final report will use the frozen evaluation protocol and reproducible run manifests. It will describe the research question, system configurations, hardware, dataset provenance and review status, matched comparison results with uncertainty, ablations, failures and limitations. It will label measured results, hypotheses, assumptions and unverified service paths.

See [progress](../PROGRESS.md) and the [evaluation protocol](../EVALUATION.md).
