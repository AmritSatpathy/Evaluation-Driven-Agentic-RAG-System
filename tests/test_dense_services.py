import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client", reason="install the dense extra for service tests")

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from evaluation_driven_agentic_rag_system.ingestion.models import ChunkConfig
from evaluation_driven_agentic_rag_system.ingestion.sources import (
    DocumentIngestion,
)
from evaluation_driven_agentic_rag_system.ingestion.store import CorpusStore
from evaluation_driven_agentic_rag_system.retrieval.benchmark import compare_exact_hnsw
from evaluation_driven_agentic_rag_system.retrieval.dense import (
    DenseFilter,
    IndexNotReady,
    QdrantDenseIndex,
)
from evaluation_driven_agentic_rag_system.retrieval.embeddings import FastEmbedProvider

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.integration


def _asset(variable: str) -> Path:
    value = os.getenv(variable)
    if not value:
        pytest.skip(f"{variable} must point to the local integration asset")
    path = Path(value).resolve()
    assert path.exists(), f"{variable} is set but the asset does not exist"
    return path


def _ports() -> tuple[int, int]:
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        return first.getsockname()[1], second.getsockname()[1]


@contextmanager
def _serve(binary: Path, directory: Path) -> Iterator[QdrantClient]:
    http, grpc = _ports()
    env = {
        **os.environ,
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(http),
        "QDRANT__SERVICE__GRPC_PORT": str(grpc),
        "QDRANT__STORAGE__STORAGE_PATH": str(directory / "storage"),
    }
    with (directory / "qdrant.log").open("ab") as log:
        process = subprocess.Popen(
            [str(binary), "--disable-telemetry"],
            cwd=directory,
            env=env,
            stdout=log,
            stderr=log,
        )
        try:
            with closing(
                QdrantClient(
                    url=f"http://127.0.0.1:{http}",
                    timeout=5,
                    check_compatibility=False,
                )
            ) as client:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        client.get_collections()
                    except (ResponseHandlingException, UnexpectedResponse):
                        time.sleep(0.1)
                    else:
                        break
                else:
                    pytest.fail((directory / "qdrant.log").read_text()[-4000:])
                yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_pinned_real_model_returns_finite_unit_vectors():
    model_dir = _asset("RAG_TEST_MODEL_DIR")
    provider = FastEmbedProvider(model_dir, batch_size=1)
    vectors = provider.embed_documents(["Database isolation", "Kubernetes deployment"])
    assert len(vectors) == 2
    assert len(vectors[0]) == provider.spec.dimension == 384
    assert sum(value**2 for value in vectors[0]) == pytest.approx(1.0)
    assert vectors[0] != vectors[1]
    assert vectors[0] == pytest.approx(
        provider.embed_documents(["Database isolation"])[0]
    )
    assert provider.embed_query("Database isolation") != vectors[0]


def test_real_qdrant_persistence_filter_updates_deletion_and_hnsw(tmp_path):
    binary = _asset("RAG_TEST_QDRANT_BINARY")
    provider = FastEmbedProvider(_asset("RAG_TEST_MODEL_DIR"), batch_size=4)
    store = CorpusStore(tmp_path / "catalog.sqlite")
    ingestion = DocumentIngestion(store)
    config = ChunkConfig()
    source = tmp_path / "source.txt"
    source.write_text(
        "Kubernetes Deployments roll out application changes. " * 80
        + "\n\nA Deployment supervises replica sets and controls rolling updates. " * 45
    )
    doc = ingestion.ingest_file(source, "test", config).document
    fixture = ingestion.ingest_file(
        ROOT / "tests/fixtures/database.html", "2026", config
    ).document

    with _serve(binary, tmp_path) as client:
        index = QdrantDenseIndex(store, client, provider, batch_size=4)
        first = index.sync()
        assert first.point_count > 3
        assert first.point_count == client.count(index.collection, exact=True).count
        info = client.get_collection(index.collection)
        assert set(info.payload_schema) >= {
            "document_id",
            "version",
            "domain",
            "page",
            "source",
        }
        exact = index.search(
            "How do Kubernetes rolling updates work?", exact=True, limit=3
        )
        assert exact[0].chunk.document_id == doc.document_id
        assert first.upserted == first.point_count
        assert index.sync().upserted == 0

    with _serve(binary, tmp_path) as client:
        reopened = QdrantDenseIndex(store, client, provider, batch_size=4)
        assert reopened.collection == first.collection
        filtered = reopened.search(
            "Which transaction isolation mode is listed?",
            exact=True,
            filters=DenseFilter(
                document_id=fixture.document_id,
                version="2026",
            ),
        )
        assert filtered
        assert all(hit.chunk.document_id == fixture.document_id for hit in filtered)
        assert reopened.sync().upserted == 0

        source.write_text(
            "Replacement documentation describes the shutdown procedure. " * 220
        )
        ingestion.ingest_file(source, "test", config)
        assert store.delete(fixture.document_id)
        with pytest.raises(IndexNotReady, match="stale"):
            reopened.search("rolling update")
        updated = reopened.sync()
        assert updated.upserted and updated.deleted
        assert updated.corpus_fingerprint != first.corpus_fingerprint
        assert not reopened.search(
            "database", filters=DenseFilter(document_id=fixture.document_id)
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if (
                client.get_collection(reopened.collection).indexed_vectors_count or 0
            ) >= updated.point_count:
                break
            time.sleep(0.2)
        result = compare_exact_hnsw(
            reopened,
            ["What is the shutdown procedure?", "Restart"],
            limit=3,
            repeats=2,
            seed=7,
        )
        assert result.indexed_vector_count >= updated.point_count
        assert result.seed == 7 and result.query_count == 2
        assert 0 <= result.mean_recall_vs_exact <= 1
        assert 0 <= result.top_one_agreement <= 1
        assert result.exact.p95_ms >= 0 and result.hnsw.p95_ms >= 0


def test_native_bm25_matches_hand_calculation_and_filters(tmp_path):
    from math import log1p
    from unittest.mock import patch

    from test_dense import FixtureEmbeddings

    from evaluation_driven_agentic_rag_system.retrieval.hybrid import (
        QdrantRetriever,
        RetrievalConfig,
        RetrievalMode,
    )
    from evaluation_driven_agentic_rag_system.retrieval.lexical import Bm25Config

    store = CorpusStore(tmp_path / "catalog.sqlite")
    ingestion = DocumentIngestion(store)
    sources = []
    for name, text in zip(
        ("double", "single", "unrelated"),
        ("quartz quartz one", "quartz two three", "four five six"),
        strict=True,
    ):
        source = tmp_path / f"{name}.txt"
        source.write_text(text)
        sources.append(
            ingestion.ingest_file(source, name, ChunkConfig()).document.source.source
        )
    with _serve(_asset("RAG_TEST_QDRANT_BINARY"), tmp_path) as client:
        provider = FixtureEmbeddings()
        index = QdrantDenseIndex(store, client, provider)
        retriever = QdrantRetriever(index)
        first = index.sync()
        assert first.upserted == 3
        with pytest.raises(IndexNotReady, match="Run retrieval-index"):
            retriever.search("quartz", mode=RetrievalMode.BM25)
        repaired = index.sync(enable_bm25=True)
        assert repaired.collection == first.collection
        assert repaired.corpus_fingerprint == first.corpus_fingerprint
        assert repaired.upserted == 0
        assert index.sync(enable_bm25=True).upserted == 0
        with patch.object(
            provider, "embed_query", side_effect=AssertionError("BM25 must not embed")
        ):
            hits = retriever.search("quartz quartz", mode=RetrievalMode.BM25)
            assert [hit.chunk.source for hit in hits] == sources[:2]
            idf = log1p((3 - 2 + 0.5) / (2 + 0.5))
            assert [hit.score for hit in hits] == pytest.approx([idf * 4.4 / 3.2, idf])
            scored = retriever.search(
                "quartz",
                mode=RetrievalMode.BM25,
                config=RetrievalConfig(bm25=Bm25Config(k1=0)),
            )
            assert [hit.score for hit in scored] == pytest.approx([idf, idf])
            assert [hit.chunk.chunk_id for hit in scored] == sorted(
                hit.chunk.chunk_id for hit in scored
            )
            restricted = retriever.search(
                "quartz",
                mode=RetrievalMode.BM25,
                filters=DenseFilter(source=sources[1], version="single"),
            )
            assert len(restricted) == 1 and restricted[0].chunk.source == sources[1]
            assert retriever.search("!", mode=RetrievalMode.BM25) == []


def test_hybrid_persistence_and_text_index_follow_catalog_updates(tmp_path):
    from test_dense import FixtureEmbeddings

    from evaluation_driven_agentic_rag_system.retrieval.hybrid import (
        QdrantRetriever,
        RetrievalConfig,
        RetrievalMode,
    )

    binary = _asset("RAG_TEST_QDRANT_BINARY")
    store = CorpusStore(tmp_path / "catalog.sqlite")
    ingestion = DocumentIngestion(store)
    config = ChunkConfig()
    primary = tmp_path / "handler.txt"
    primary.write_text("service handler statusCode ERR_TIMEOUT")
    unrelated = tmp_path / "backup.txt"
    unrelated.write_text("database archive restore")
    first = ingestion.ingest_file(primary, "1", config).document
    second = ingestion.ingest_file(unrelated, "2", config).document
    with _serve(binary, tmp_path) as client:
        index = QdrantDenseIndex(store, client, FixtureEmbeddings(), batch_size=1)
        assert index.sync(enable_bm25=True).upserted == 2
        retriever = QdrantRetriever(index)
        camel = retriever.search("statusCode", mode=RetrievalMode.BM25)
        snake = retriever.search("status_code", mode=RetrievalMode.BM25)
        assert camel == snake
        assert [hit.chunk.document_id for hit in snake] == [first.document_id]
        hybrid = retriever.search(
            "ERR_TIMEOUT",
            filters=DenseFilter(version="1"),
            config=RetrievalConfig(exact=True, group_by_document=True),
        )
        assert len(hybrid) == 1
        assert hybrid[0].chunk.document_id == first.document_id
        assert hybrid[0].bm25.rank == hybrid[0].dense.rank == 1
        assert hybrid[0].score == pytest.approx(2 / 61)

    with _serve(binary, tmp_path) as client:
        index = QdrantDenseIndex(store, client, FixtureEmbeddings(), batch_size=1)
        retriever = QdrantRetriever(index)
        assert retriever.search("ERR_TIMEOUT", mode=RetrievalMode.BM25)
        primary.write_text("service handler ERR_RECOVERED")
        ingestion.ingest_file(primary, "1", config)
        assert store.delete(second.document_id)
        with pytest.raises(IndexNotReady, match="stale"):
            retriever.search("ERR_TIMEOUT", mode=RetrievalMode.BM25)
        # The original dense sync updates the shared points and keeps BM25 consistent.
        updated = index.sync()
        assert (updated.upserted, updated.deleted, updated.point_count) == (1, 2, 1)
        assert retriever.search("TIMEOUT", mode=RetrievalMode.BM25) == []
        found = retriever.search("ERR_RECOVERED", mode=RetrievalMode.BM25)
        assert [hit.chunk.document_id for hit in found] == [first.document_id]
        assert retriever.search("archive", mode=RetrievalMode.BM25) == []
        assert retriever.search("service", filters=DenseFilter(version="2")) == []
