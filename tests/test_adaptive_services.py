import pytest

pytest.importorskip(
    "langgraph", reason="install the agent extra for adaptive integration tests"
)

from test_adaptive import BRIDGE_QUERY, CiteContext
from test_dense_services import _asset, _serve

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerStatus,
    BaselineConfig,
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
from evaluation_driven_agentic_rag_system.workflow.adaptive import SearchPurpose
from evaluation_driven_agentic_rag_system.workflow.graph import (
    AgenticRAG,
    WorkflowConfig,
)

pytestmark = pytest.mark.integration


def test_real_qdrant_transfers_a_discovered_identifier_to_the_second_source(tmp_path):
    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    model = _asset("RAG_TEST_MODEL_DIR")
    store = CorpusStore(tmp_path / "catalog.sqlite")
    deployment = tmp_path / "deployment.md"
    deployment.write_text(
        "# Deployment\n\nThe Deployment's `.spec.selector` field defines which Pods its ReplicaSet manages.",
        encoding="utf-8",
    )
    service = tmp_path / "service.md"
    service.write_text(
        "# Service\n\nWhen a Service has no selector, its EndpointSlices are not created automatically.",
        encoding="utf-8",
    )
    ingestion = DocumentIngestion(store)
    for path in (deployment, service):
        ingestion.ingest_file(path, "1", ChunkConfig())
    with _serve(qdrant, tmp_path) as client:
        index = QdrantDenseIndex(store, client, FastEmbedProvider(model))
        index.sync(enable_bm25=True)
        graph = AgenticRAG(QdrantRetriever(index), CiteContext())
        try:
            result = graph.invoke(
                BRIDGE_QUERY,
                config=WorkflowConfig(
                    adaptive_retrieval=True,
                    baseline=BaselineConfig(
                        retrieval=RetrievalConfig(limit=1, exact=True),
                        max_context_chunks=1,
                    ),
                ),
            )
            full = graph.invoke(
                BRIDGE_QUERY,
                config=WorkflowConfig(
                    adaptive_retrieval=True,
                    baseline=BaselineConfig(
                        retrieval=RetrievalConfig(limit=2, exact=True),
                        max_context_chunks=2,
                    ),
                ),
            )
        finally:
            graph.close()
    assert result.answer.status == AnswerStatus.ABSTAINED
    assert full.answer.status == AnswerStatus.ANSWERED, full
    assert full.usage.retrieval_calls == 2
    assert full.adaptive.bridge.identifier == ".spec.selector"
    followup = full.adaptive.searches[-1]
    assert (
        followup.purpose == SearchPurpose.BRIDGE_FOLLOWUP
        and "`selector`" in followup.text
    )
    assert {citation.title for citation in full.answer.citations} == {
        "Deployment",
        "Service",
    }
