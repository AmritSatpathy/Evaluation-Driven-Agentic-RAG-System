import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from evaluation_driven_agentic_rag_system.cli import main
from evaluation_driven_agentic_rag_system.ingestion.models import (
    ChunkConfig,
    ChunkStrategy,
    DocumentFormat,
    IngestStatus,
    SourceSpec,
    content_hash,
)
from evaluation_driven_agentic_rag_system.ingestion.sources import (
    DocumentIngestion,
    ManifestEntry,
    load_manifest,
)
from evaluation_driven_agentic_rag_system.ingestion.store import CorpusStore

FIXTURES = Path(__file__).parent / "fixtures"


def test_reopen_m1_catalog_initializes_revision_without_changing_documents(tmp_path):
    path = tmp_path / "m1.sqlite"
    store = CorpusStore(path)
    result = DocumentIngestion(store).ingest_file(
        FIXTURES / "runtime.txt", "1", ChunkConfig()
    )
    chunks = store.get_chunks(result.document.document_id)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute("DROP TABLE corpus_state")
    finally:
        connection.close()

    migrated = CorpusStore(path)
    assert migrated.inspect(result.document.document_id) == (result.document, chunks)
    with migrated.read_version() as first:
        assert first.revision == 0
    reopened = CorpusStore(path)
    with reopened.read_version() as second:
        assert second == first


def test_exclusive_index_refresh_waits_for_active_search_revision(tmp_path):
    store = CorpusStore(tmp_path / "corpus.sqlite")
    started, acquired = Event(), Event()

    def refresh():
        started.set()
        with store.indexing_snapshot() as (version, rows):
            assert list(rows) == []
            acquired.set()
            return version

    with ThreadPoolExecutor(max_workers=1) as executor:
        with store.read_version() as version:
            future = executor.submit(refresh)
            assert started.wait(2)
            assert not acquired.wait(0.15)
        assert future.result(timeout=5) == version


def test_lifecycle_persists_ids_updates_deletes_and_reindexes(tmp_path):
    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)
    path = tmp_path / "service.md"
    path.write_bytes((FIXTURES / path.name).read_bytes())
    config = ChunkConfig()

    first = ingestion.ingest_file(path, "1.0", config)
    document_id = first.document.document_id
    old_chunks = store.get_chunks(document_id)
    assert first.status == IngestStatus.CREATED
    assert first.document.ingested_at.endswith("+00:00")
    assert first.document.sha256 == content_hash(path.read_bytes())
    assert CorpusStore(store.path).get_chunks(document_id) == old_chunks
    repeated = ingestion.ingest_file(path, "1.0", config)
    assert repeated.status == IngestStatus.UNCHANGED
    assert repeated.document == first.document

    path.write_text("# Changed\n\nReplacement.", encoding="utf-8")
    update = ingestion.ingest_file(path, "1.0", config)
    assert update.status == IngestStatus.UPDATED
    assert update.document.document_id == document_id
    assert store.get_chunks(document_id)[0].title == "Changed"
    assert not (
        {c.chunk_id for c in old_chunks}
        & {c.chunk_id for c in store.get_chunks(document_id)}
    )

    snapshot = ingestion.ingest_file(path, "2.0", config)
    assert snapshot.document.document_id != document_id
    assert snapshot.duplicate_document_ids == (document_id,)
    path.unlink()
    new_config = ChunkConfig(ChunkStrategy.TOKEN, 2, 0)
    assert store.reindex(document_id, new_config).status == IngestStatus.UPDATED
    assert store.reindex(document_id, new_config).status == IngestStatus.UNCHANGED
    assert store.delete(document_id)
    assert not store.delete(document_id)
    assert store.get(document_id) is None
    assert store.get_chunks(document_id) == ()
    assert store.get(snapshot.document.document_id) == snapshot.document


def test_concurrent_identical_ingestion_creates_one_document(tmp_path):
    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)

    def ingest(_):
        return ingestion.ingest_file(
            FIXTURES / "runtime.txt", "1", ChunkConfig()
        ).status

    with ThreadPoolExecutor(max_workers=4) as executor:
        statuses = list(executor.map(ingest, range(8)))
    assert statuses.count(IngestStatus.CREATED) == 1
    assert statuses.count(IngestStatus.UNCHANGED) == 7
    assert len(store.list_documents()) == 1


def test_failed_chunk_write_rolls_back_metadata_and_chunks(tmp_path, monkeypatch):
    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)
    result = ingestion.ingest_file(FIXTURES / "service.md", "1", ChunkConfig())
    document_id = result.document.document_id
    chunks = store.get_chunks(document_id)

    def fail(*args):
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(
        "evaluation_driven_agentic_rag_system.ingestion.store.chunk_document", fail
    )
    with pytest.raises(RuntimeError, match="synthetic write failure"):
        store.reindex(document_id, ChunkConfig(ChunkStrategy.FIXED, 15, 0))
    assert store.get(document_id) == result.document
    assert store.get_chunks(document_id) == chunks


def test_snapshot_enforces_pinned_bytes_and_keeps_url_provenance(tmp_path):
    raw = (FIXTURES / "runtime.txt").read_bytes()
    filename = "snapshot.txt"
    path = tmp_path / filename
    path.write_bytes(raw)
    source = SourceSpec(
        "https://example.org/runtime.txt",
        "1",
        DocumentFormat.TEXT,
        expected_sha256=content_hash(raw),
    )
    entry = ManifestEntry(filename, source)
    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)
    result = ingestion.ingest_approved(entry, ChunkConfig(), snapshot_dir=tmp_path)
    assert result.document.source == source
    assert store.get_chunks(source.document_id)[0].source == source.source
    path.write_bytes(b"modified fixture")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingestion.ingest_approved(entry, ChunkConfig(), snapshot_dir=tmp_path)
    assert store.get(source.document_id) == result.document


def test_manifest_and_source_size_constraints(tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        ManifestEntry(
            "local.txt",
            SourceSpec(
                "http://example.org/local.txt",
                "1",
                DocumentFormat.TEXT,
                expected_sha256="0" * 64,
            ),
        )
    with pytest.raises(ValueError, match="simple filename"):
        ManifestEntry(
            "../sample", SourceSpec("https://example.org", "1", DocumentFormat.TEXT)
        )
    with pytest.raises(ValueError, match="byte limit"):
        store = CorpusStore(tmp_path / "index.sqlite")
        DocumentIngestion(store, max_bytes=2).ingest_file(
            FIXTURES / "runtime.txt", "1", ChunkConfig()
        )
    entries = load_manifest(Path(__file__).parents[1] / "corpus" / "sources.json")
    assert len(entries) == 6
    assert {entry.source.domain for entry in entries} == {
        "fastapi",
        "kubernetes",
        "postgresql",
    }


def test_cli_roundtrip(tmp_path, capsys):
    db = ["--db", str(tmp_path / "corpus.sqlite")]
    main([*db, "ingest", str(FIXTURES / "database.html"), "--version", "fixture"])
    document = json.loads(capsys.readouterr().out)["document"]
    main([*db, "show", document["document_id"]])
    output = json.loads(capsys.readouterr().out)
    assert output["document"] == document
    assert output["chunks"][0]["heading"] == "Quartz database"
    main([*db, "delete", document["document_id"]])
    capsys.readouterr()
    main([*db, "list"])
    assert json.loads(capsys.readouterr().out) == []


def test_normalized_pin_allows_chrome_changes_and_rejects_content_changes(tmp_path):
    from evaluation_driven_agentic_rag_system.ingestion.parsers import parse_document

    first = (
        b'<main><h1>Manual</h1><p>Read committed.</p></main><script src="old"></script>'
    )
    second = first.replace(b'"old"', b'"new"')
    digest = parse_document(first, DocumentFormat.HTML).sha256
    source = SourceSpec(
        "https://example.org/manual.html",
        "1",
        DocumentFormat.HTML,
        expected_normalized_sha256=digest,
    )
    entry = ManifestEntry("manual.html", source)
    path = tmp_path / entry.filename
    store = CorpusStore(tmp_path / "corpus.sqlite")
    ingestion = DocumentIngestion(store)

    path.write_bytes(first)
    initial = ingestion.ingest_approved(entry, ChunkConfig(), snapshot_dir=tmp_path)
    chunks = store.get_chunks(source.document_id)
    path.write_bytes(second)
    update = ingestion.ingest_approved(entry, ChunkConfig(), snapshot_dir=tmp_path)
    assert initial.document.sha256 != update.document.sha256
    assert (
        initial.document.normalized_sha256
        == update.document.normalized_sha256
        == digest
    )
    assert store.get_chunks(source.document_id) == chunks
    path.write_bytes(second.replace(b"committed", b"uncommitted"))
    with pytest.raises(ValueError, match="Normalized SHA-256 mismatch"):
        ingestion.ingest_approved(entry, ChunkConfig(), snapshot_dir=tmp_path)
    assert store.get(source.document_id) == update.document
