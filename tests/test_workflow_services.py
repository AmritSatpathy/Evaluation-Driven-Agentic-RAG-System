import pytest

pytest.importorskip("langgraph", reason="install the agent extra for workflow tests")
httpx = pytest.importorskip("httpx", reason="install the agent extra for service tests")

from test_baseline_services import serve_local_generation
from test_dense_services import _asset, _serve

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerStatus,
    BaselineConfig,
)
from evaluation_driven_agentic_rag_system.generation.providers import (
    OpenAICompatibleGenerator,
)
from evaluation_driven_agentic_rag_system.ingestion.models import ChunkConfig
from evaluation_driven_agentic_rag_system.ingestion.sources import DocumentIngestion
from evaluation_driven_agentic_rag_system.ingestion.store import CorpusStore
from evaluation_driven_agentic_rag_system.retrieval.dense import QdrantDenseIndex
from evaluation_driven_agentic_rag_system.retrieval.embeddings import FastEmbedProvider
from evaluation_driven_agentic_rag_system.retrieval.hybrid import (
    QdrantRetriever,
    RetrievalConfig,
)
from evaluation_driven_agentic_rag_system.workflow.graph import (
    AgenticRAG,
    WorkflowConfig,
)
from evaluation_driven_agentic_rag_system.workflow.routing import RoutingMode

pytestmark = pytest.mark.integration


def test_real_router_qdrant_and_generator(tmp_path):
    binary = _asset("RAG_TEST_LLAMA_BINARY")
    generator_model = _asset("RAG_TEST_GENERATOR_MODEL")
    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    embedding_dir = _asset("RAG_TEST_MODEL_DIR")
    store = CorpusStore(tmp_path / "catalog.sqlite")
    source = tmp_path / "quartz.md"
    source.write_text(
        "# Quartz service\n\nThe Quartz status endpoint is GET /status. It returns readiness as JSON.",
        encoding="utf-8",
    )
    DocumentIngestion(store).ingest_file(source, "1", ChunkConfig())
    with (
        _serve(qdrant, tmp_path) as client,
        serve_local_generation(binary, generator_model, tmp_path) as url,
        httpx.Client(base_url=url, trust_env=False) as chat,
    ):
        index = QdrantDenseIndex(store, client, FastEmbedProvider(embedding_dir))
        index.sync(enable_bm25=True)
        graph = AgenticRAG(
            QdrantRetriever(index),
            OpenAICompatibleGenerator(chat, "qwen-local", send_seed=True),
        )
        try:
            result = graph.invoke(
                "What is the Quartz service's `GET /status` endpoint?",
                config=WorkflowConfig(
                    routing=RoutingMode.MODEL,
                    baseline=BaselineConfig(
                        retrieval=RetrievalConfig(limit=1, exact=True),
                        max_context_chunks=1,
                    ),
                ),
            )
        finally:
            graph.close()
    assert result.decision.source == "model", result
    assert result.decision.route.retrieval_mode is not None, result
    assert result.answer.status == AnswerStatus.ANSWERED, result
    assert "/status" in result.answer.answer
    assert result.answer.citations[0].title == "Quartz service"
    assert result.usage.model_calls == 2 and result.usage.retrieval_calls == 1
    assert result.usage.reported_input_tokens and result.usage.reported_output_tokens
    assert result.stages[-1].node == "validate_output"
