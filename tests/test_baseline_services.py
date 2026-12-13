import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

httpx = pytest.importorskip(
    "httpx", reason="install the rag extra for generation tests"
)
pytest.importorskip("qdrant_client", reason="install the rag extra for service tests")

from test_dense_services import _asset, _serve

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerStatus,
    BaselineConfig,
    BaselineRAG,
)
from evaluation_driven_agentic_rag_system.generation.providers import (
    GenerationConfig,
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
    RetrievalMode,
)
from evaluation_driven_agentic_rag_system.retrieval.rerank import (
    FastEmbedReranker,
    RerankStatus,
)

pytestmark = pytest.mark.integration


@contextmanager
def serve_local_generation(binary: Path, model: Path, directory: Path) -> Iterator[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = directory / "llama.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [
                str(binary),
                "--model",
                str(model),
                "--alias",
                "qwen-local",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--threads",
                "4",
                "--n-gpu-layers",
                "0",
                "--ctx-size",
                "4096",
                "--parallel",
                "1",
            ],
            cwd=directory,
            stdout=log,
            stderr=log,
        )
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        ready = client.get(url + "/health").is_success
                    except httpx.TransportError:
                        ready = False
                    if ready:
                        break
                    time.sleep(0.1)
                else:
                    pytest.fail(log_path.read_text()[-3500:])
            yield url + "/v1"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_real_minilm_scores_query_and_passage_pairs():
    import math

    model = FastEmbedReranker(_asset("RAG_TEST_RERANKER_DIR"), batch_size=1)
    passages = [
        "Water boils at 100 degrees Celsius at standard pressure.",
        "A Deployment manages replica sets.",
    ]
    scores = model.score(
        "At what temperature does water boil at standard pressure?", passages
    )
    assert len(scores) == 2 and all(map(math.isfinite, scores))
    assert scores[0] > scores[1]
    assert model.fingerprint
    assert model.score(
        "At what temperature does water boil at standard pressure?", passages
    ) == pytest.approx(scores)


def test_real_local_baseline_retrieval_reranking_and_generation(tmp_path):
    binary = _asset("RAG_TEST_LLAMA_BINARY")
    generator_model = _asset("RAG_TEST_GENERATOR_MODEL")
    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    embeddings = FastEmbedProvider(_asset("RAG_TEST_MODEL_DIR"), batch_size=2)
    reranker = FastEmbedReranker(_asset("RAG_TEST_RERANKER_DIR"), batch_size=2)

    store = CorpusStore(tmp_path / "catalog.sqlite")
    ingestion = DocumentIngestion(store)
    target = tmp_path / "service.md"
    target.write_text(
        "# Quartz service\n\nThe Quartz status endpoint is GET /status. It returns service readiness as JSON."
    )
    ingestion.ingest_file(target, "1", ChunkConfig())
    other = tmp_path / "database.md"
    other.write_text(
        "# Quartz database\n\nThe storage driver records transactions in a write-ahead log."
    )
    ingestion.ingest_file(other, "1", ChunkConfig())

    with (
        _serve(qdrant, tmp_path) as qdrant_client,
        serve_local_generation(binary, generator_model, tmp_path) as url,
        httpx.Client(base_url=url, trust_env=False) as chat,
    ):
        index = QdrantDenseIndex(store, qdrant_client, embeddings)
        assert index.sync(enable_bm25=True).point_count == 2
        generator = OpenAICompatibleGenerator(chat, "qwen-local", send_seed=True)
        result = BaselineRAG(QdrantRetriever(index), generator, reranker).answer(
            "What is the Quartz service's status endpoint?",
            config=BaselineConfig(
                mode=RetrievalMode.HYBRID,
                retrieval=RetrievalConfig(limit=2, exact=True),
                max_context_chunks=1,
                generation=GenerationConfig(max_output_tokens=128),
            ),
        )
        assert result.status == AnswerStatus.ANSWERED, result
        assert "/status" in result.answer
        assert result.citations[0].title == "Quartz service"
        assert result.trace.rerank_status == RerankStatus.APPLIED
        assert result.trace.input_tokens and result.trace.output_tokens
