from dataclasses import replace

import pytest

from evaluation_driven_agentic_rag_system.ingestion.models import ChunkConfig
from evaluation_driven_agentic_rag_system.ingestion.sources import DocumentIngestion
from evaluation_driven_agentic_rag_system.ingestion.store import CorpusStore
from evaluation_driven_agentic_rag_system.retrieval.embeddings import (
    Distance,
    EmbeddingSpec,
    checked_vector,
)

pytest.importorskip(
    "qdrant_client", reason="install the dense extra for dense index tests"
)

from qdrant_client import QdrantClient

from evaluation_driven_agentic_rag_system.retrieval.dense import (
    DenseFilter,
    IndexNotReady,
    QdrantDenseIndex,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:Payload indexes have no effect in the local Qdrant"
)


class FixtureEmbeddings:
    def __init__(self, revision="1"):
        self.spec = EmbeddingSpec("test-only", revision, 3, Distance.COSINE, True)
        self.batches = []
        self.fail = False

    def embed_documents(self, texts):
        self.batches.append(tuple(texts))
        if self.fail:
            raise ValueError("Synthetic embedding failure")
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        if "database" in text:
            return [1, 0, 0]
        if "service" in text:
            return [0, 1, 0]
        return [0, 0, 1]


def test_shape_norm_and_backend_fingerprint():
    spec = EmbeddingSpec("example", "r1", 3, Distance.COSINE, True)
    assert checked_vector([1.0, 0.0, 0.0], spec) == [1, 0, 0]
    with pytest.raises(ValueError, match="3 finite"):
        checked_vector([1.0, 0.0], spec)
    with pytest.raises(ValueError, match="finite"):
        checked_vector([1.0, 0.0, float("inf")], spec)
    with pytest.raises(ValueError, match="unit-length"):
        checked_vector([2.0, 0.0, 0.0], spec)
    with pytest.raises(ValueError, match="nonzero"):
        checked_vector([0, 0, 0], replace(spec, normalized=False))
    for modified in (
        replace(spec, revision="r2"),
        replace(spec, query_prefix="query: "),
        replace(spec, distance=Distance.DOT),
        replace(spec, implementation="new artifact"),
    ):
        assert modified.fingerprint != spec.fingerprint


def test_index_sync_and_search_use_current_catalog_revision(tmp_path):
    store = CorpusStore(tmp_path / "corpus.sqlite")
    config = ChunkConfig()
    ingestion = DocumentIngestion(store)
    database_file = tmp_path / "db.txt"
    database_file.write_text("database transactions")
    service_file = tmp_path / "service.txt"
    service_file.write_text("service routing")
    database = ingestion.ingest_file(database_file, "1.1", config).document

    client = QdrantClient(":memory:")
    try:
        first_index = QdrantDenseIndex(store, client, FixtureEmbeddings(), batch_size=1)
        first = first_index.sync()
        assert first.upserted == first.point_count == 1
        assert (
            first_index.search("database", exact=True)[0].chunk.document_id
            == database.document_id
        )
        ingestion.ingest_file(database_file, "1.1", config)
        assert first_index.sync().upserted == 0

        service = ingestion.ingest_file(service_file, "2.0", config).document
        with pytest.raises(IndexNotReady, match="stale"):
            first_index.search("service")
        second = first_index.sync()
        assert second.catalog_revision > first.catalog_revision
        assert second.corpus_fingerprint != first.corpus_fingerprint
        assert second.point_count == 2
        assert second.upserted == 1
        assert [
            hit.chunk.document_id for hit in first_index.search("service", exact=True)
        ] == [
            service.document_id,
            database.document_id,
        ]
        assert first_index.search("database", filters=DenseFilter(version="2.0"))[
            0
        ].chunk.source == str(service_file)
        assert not first_index.search("service", filters=DenseFilter(domain="unknown"))

        assert store.delete(service.document_id)
        third = first_index.sync()
        assert (third.upserted, third.deleted, third.point_count) == (0, 1, 1)
        assert third.corpus_fingerprint == first.corpus_fingerprint
        assert first_index.sync().deleted == 0
        new_profile = QdrantDenseIndex(store, client, FixtureEmbeddings(revision="2"))
        assert new_profile.collection != first_index.collection
        with pytest.raises(IndexNotReady, match="does not exist"):
            new_profile.search("database")
        assert new_profile.sync().point_count == 1
    finally:
        client.close()


def test_failed_partial_sync_retries_without_reembedding_finished_batches(tmp_path):
    from unittest.mock import patch

    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)
    for n in range(3):
        source = tmp_path / f"doc{n}.txt"
        source.write_text(f"service example {n}")
        ingestion.ingest_file(source, "1", ChunkConfig())
    embeddings = FixtureEmbeddings()
    client = QdrantClient(":memory:")
    index = QdrantDenseIndex(store, client, embeddings, batch_size=1)
    original = embeddings.embed_documents

    def fail_second(texts):
        if embeddings.batches:
            raise ValueError("Synthetic interruption after a committed batch")
        return original(texts)

    try:
        with (
            patch.object(embeddings, "embed_documents", side_effect=fail_second),
            pytest.raises(ValueError, match="interruption"),
        ):
            index.sync()
        assert client.count(index.collection, exact=True).count == 1
        with pytest.raises(IndexNotReady, match="incomplete"):
            index.search("service")
        repaired = index.sync()
        assert repaired.point_count == 3
        assert repaired.upserted == 2
        assert len(index.search("service")) == 3
    finally:
        client.close()
