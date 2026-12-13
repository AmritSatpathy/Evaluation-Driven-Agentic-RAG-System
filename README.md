# Evaluation-Driven Agentic RAG System

This project investigates whether adaptive retrieval can improve grounded technical question answering at controlled token and latency budgets. The implementation covers reproducible document ingestion, native BM25 and hybrid retrieval in Qdrant, CPU cross-encoder reranking, single-pass RAG, bounded LangGraph routing, adaptive retrieval, controlled local MCP tools, and opt-in claim verification with abstention.

The initial manifest fingerprints six upstream documents from FastAPI, PostgreSQL and Kubernetes. The ingestion CLI manages a persistent SQLite catalog. The retrieval CLI synchronizes Qdrant, supports provenance filters, and compares BM25, BGE-small dense search, and reciprocal rank fusion on document labels. The baseline returns a structured answer with resolved citations or an abstention. The graph adds fixed, deterministic and model-selected routes with explicit call and time limits. The adaptive workflow supports acronym expansion, decomposition and evidence-derived follow-up queries. An opt-in MCP route handles bounded arithmetic and PostgreSQL error-code lookup. A guarded document route checks citation completeness and claim support against fitted excerpts. Held-out evaluation and serving remain upcoming milestones.

- [Quickstart](QUICKSTART.md)
- [Design](DESIGN.md) and [research review](RESEARCH.md)
- [Benchmark protocol](EVALUATION.md) and [experiment status](EXPERIMENTS.md)
- [Milestones](PLANS.md) and [implementation progress](PROGRESS.md)
- [Security boundaries](SECURITY.md) and [technical report](report/README.md)
