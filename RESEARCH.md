# Research review

Reviewed 12 December 2026. The papers below motivate design choices and testable hypotheses for this corpus. Their published results come from their own tasks and experimental settings.

## Retrieval and ranking

| Work | Mechanism and project implication |
| --- | --- |
| Lewis et al., [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) | Marginalizes generation over latent retrieved passages. The project baseline will instead condition a fixed generator on a constructed evidence context. Its purpose is to isolate the effect of changing retrieval and control flow. |
| Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) | Independently encodes questions and passages for efficient maximum-inner-product search. Contrastive training makes passage ranking depend on training positives and negatives. The embedding baseline will use pretrained weights and measure transfer to version-specific technical queries. |
| Robertson and Zaragoza, [BM25 and Beyond](https://scispace.com/pdf/the-probabilistic-relevance-framework-290mics7xy.pdf) | Term frequency saturation and document length normalization make lexical search a strong, interpretable baseline. Technical identifiers and error strings motivate reporting results by query type and recording tokenization. |
| Cormack, Clarke and Büttcher, [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) | Combines rank positions from different retrievers and avoids calibration of their raw scores. Candidate depth and the rank constant determine how much evidence is available for fusion. |
| Reimers and Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) | Siamese or triplet encoders yield reusable sentence representations. This motivates separate embedding of queries and content and batching of corpus embeddings. Model revision, query prefix, distance, normalization, and truncation will be recorded. |
| [Cross-encoder usage and MS MARCO models](https://sbert.net/docs/cross_encoder/pretrained_models.html) | A cross-encoder scores a query and passage jointly. Run the small MiniLM model only on a candidate pool and report reranking cost separately. Scores from this model are ranking signals. |
| Khattab and Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) | Late interaction retains token embeddings and uses similarity of the best document token for each query token. The added storage and indexing complexity makes it a future research comparison. |

For chunk $d$, token $t$, corpus size $N$, document frequency $n_t$, and mean length $\bar L$, a positive-IDF BM25 variant used as the reference specification is

$$
\operatorname{BM25}(q,d)=\sum_{t\in\operatorname{unique}(q)}
\log\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
\frac{f_{t,d}(k_1+1)}{f_{t,d}+k_1(1-b+b|d|/\bar L)}.
$$

Larger $k_1$ slows saturation and $b$ controls length normalization. M3 uses Qdrant 1.20 native BM25 on a scored text index. A real-server test with three equal-length documents checks its output against the equation above. The code tokenizer expands identifiers at case changes and underscores and retains full identifiers. Thus `statusCode` and `status_code` can match the same chunks. BM25 admits partial token matches, including common components such as `ERR`. [Qdrant full-text search](https://qdrant.tech/documentation/search/text-search/full-text-search/), [Qdrant 1.20 tokenizer behavior](https://qdrant.tech/blog/qdrant-1.20.x/).

For nonzero vectors, cosine is $q\cdot d/(\|q\|_2\|d\|_2)$ and reduces to a dot product after L2 normalization. Exact retrieval is the ranking oracle for evaluating approximate nearest-neighbor search with the same embeddings. It is a separate comparison from retrieval relevance. A joint reranker produces a learned score $f_\theta(q,d)$ for each pair. ColBERT instead uses $\sum_i\max_j q_i^\top d_j$ over contextual token vectors. [Qdrant query API](https://api.qdrant.tech/api-reference/search/query-points), [BGE small English model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [ColBERT](https://arxiv.org/abs/2004.12832).

M2 runs quantized BGE on CPU via FastEmbed. HNSW navigates progressively denser layers of a proximity graph and maintains a candidate list at the base layer. A larger search `ef` can visit more candidates, trading latency for potential agreement with exact search. On small collections Qdrant can prefer a scan, so the local experiment checks indexed vector counts and configures small indexing and full-scan thresholds. [Qdrant indexing](https://qdrant.tech/documentation/manage-data/indexing/), [FastEmbed source](https://github.com/qdrant/fastembed/blob/main/fastembed/text/text_embedding.py), [Quantized BGE artifacts](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q).

The application implements $\sum_{r:d\in r} w_r/(k+\operatorname{rank}_r(d))$. It uses one-based ranks, one contribution per retriever after deduplication, and a stable ID for ties. Equal arm weights recover standard RRF. This makes fusion independent of score calibration and allows each contribution to be audited. Qdrant's server fusion uses its own rank and weight conventions. [RRF paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), [Qdrant fusion semantics](https://qdrant.tech/documentation/search/hybrid-queries/).

M4 uses the pinned Xenova MiniLM ONNX export to score query/passage pairs from the same shortlist. Measure evidence hits and reciprocal rank before and after crossing the candidate budget with exact dense and hybrid first stages. Added reranker latency reflects model inference and ordering, and must be interpreted with shortlist size, paired inputs, and hardware. [FastEmbed reranker reference](https://qdrant.tech/documentation/fastembed/fastembed-rerankers/).

## Adaptive evidence collection

| Work | Mechanism and project implication |
| --- | --- |
| Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) | Interleaves reasoning and environment actions. A state machine with validated actions and hard call limits is the production adaptation here. |
| Asai et al., [Self-RAG](https://arxiv.org/abs/2310.11511) | Trains a model to retrieve and critique using reflection tokens. The proposed system will approximate the decision points using separately tested routing and evidence checks while keeping generation weights fixed. |
| Yan et al., [Corrective RAG](https://arxiv.org/html/2401.15884) | Grades retrieval quality and applies corrective actions. The proposed offline analogue retries with bounded rewriting or decomposition and abstains when evidence is still insufficient. |
| Es et al., [RAGAS](https://arxiv.org/abs/2309.15217) | Separates evidence use, answer relevance, and context quality. Judge models introduce their own failure modes. Use reference-based factual correctness and independent human adjudication alongside faithfulness. |

Compare adaptive retrieval on identical question IDs with fixed retrieval and hold the prompt, generator, and context cap constant wherever the ablation permits. More retrieval may increase evidence coverage, but it can add irrelevant context and increase latency. A judge score is a measurement with noise. The calibration and abstention protocol lives in [EVALUATION.md](EVALUATION.md). [RAGAS metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/), [RAGAS factual correctness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/factual_correctness/).

M5 uses LangGraph conditional edges to constrain routing and implements a schema-checked model choice alongside fixed and deterministic controls. An empty first-stage list can justify one fallback attempt. This experiment uses no inferred probability of answer correctness. Additional search strategies and validation thresholds remain separate experimental interventions. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api).

M6 separates independent clause decomposition from an evidence-conditioned bridge. In the bridge, the second query depends on a literal identifier retrieved in the first hop. Similar work studies model-driven decomposition, interleaving and recovery of missing key entities. This project uses a deterministic, narrower planner and measures supporting-context recovery under explicit budgets. [Ammann et al. on decomposition](https://aclanthology.org/2025.acl-srw.32/), [Trivedi et al. on interleaved retrieval](https://aclanthology.org/2023.acl-long.557/), [Zhu et al. on missing bridge entities](https://aclanthology.org/2025.acl-long.1089/).

## Citation support and abstention

ALCE evaluates the support and coverage of citations separately from answer correctness. M8 resolves citation IDs locally, checks each claim against its named excerpts, and asks a schema-constrained judge about support, conflict and completeness. The lexical gates use a validation split to pick operating thresholds. Held-out experiments should report coverage and error among answered requests, in line with selective prediction. Local overlap and categorical judge results provide no probability estimate. [Gao et al. on citation evaluation](https://aclanthology.org/2023.emnlp-main.398/), [Geifman and El-Yaniv on selective classification](https://arxiv.org/abs/1705.08500).

M8 layers content screening with separate instructions and data, locally resolved citation IDs, and deterministic authorization for tool calls. Denylists cover recognizable patterns and have finite scope. Compare attack success across boundaries using harmless corpus and tool fixtures, and include misses and false refusals. [OWASP prompt injection prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html).

## Official implementation references

| Component | API to validate at its implementation milestone |
| --- | --- |
| LangGraph | Typed state, compiled StateGraph, conditional edges, explicit termination and independent budgets. [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| Qdrant | Query Points, named vectors, filters, candidate prefetch, exact search, BM25 generation and server/client compatibility. [Hybrid queries](https://qdrant.tech/documentation/search/hybrid-queries/), [Query Points](https://api.qdrant.tech/api-reference/search/query-points) |
| MCP | M7 pins Python SDK 2.3.0. Its client opens a stdio subprocess, negotiates the protocol, lists tools and calls the locally authorized capability. Local schemas define arguments and outputs independently of discovery metadata. [SDK release](https://pypi.org/project/mcp/2.3.0/), [Client transports](https://py.sdk.modelcontextprotocol.io/client/transports/), [MCP security](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices) |
| RAGAS | Use Collections API metric instances and explicit evaluator models. Record missing results, configurations, and errors. [Faithfulness API](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/) |
| Langfuse | Use OpenTelemetry-based observations and current score APIs. SDK v5 requires a compatible deployment and runtime verification of export and read-back. [Instrumentation](https://langfuse.com/docs/observability/sdk/instrumentation), [SDK compatibility](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5) |
| FastAPI | Use lifespan resources and a streaming response that distinguishes partial output from verified terminal results. [Lifespan](https://fastapi.tiangolo.com/advanced/lifespan/), [Streaming](https://fastapi.tiangolo.com/advanced/stream-data/) |
| Ingestion | Use markdown-it-py token maps for Markdown structure and pypdf for the PDF text layer. [Markdown token maps](https://markdown-it-py.readthedocs.io/en/latest/using.html), [pypdf extraction limits](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) |

The ACM DOI resolver for RRF and the original publisher page for BM25 could not be opened during review. The author-hosted RRF PDF and a mirror of the Robertson–Zaragoza text provided the accessible versions. Exact runtime compatibility, benchmark gains, and model fit within laptop GPU memory remain unverified.
