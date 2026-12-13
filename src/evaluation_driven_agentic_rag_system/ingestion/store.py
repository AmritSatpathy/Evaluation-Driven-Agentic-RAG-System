"""Transactional local source of truth for normalized documents and chunks."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .chunking import chunk_document
from .models import (
    Chunk,
    ChunkConfig,
    Document,
    IngestResult,
    IngestStatus,
    ParsedDocument,
    Section,
    SourceSpec,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    metadata TEXT NOT NULL,
    parsed TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_by_hash ON documents(sha256);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    metadata TEXT NOT NULL,
    UNIQUE (document_id, position)
);
CREATE TABLE IF NOT EXISTS corpus_state (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    catalog_id TEXT NOT NULL,
    revision INTEGER NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class CatalogVersion:
    catalog_id: str
    revision: int


def _document(value: str) -> Document:
    fields = json.loads(value)
    fields["source"] = SourceSpec(**fields["source"])
    fields["chunk_config"] = ChunkConfig(**fields["chunk_config"])
    return Document(**fields)


def _parsed(value: str) -> ParsedDocument:
    fields = json.loads(value)
    sections = []
    for section in fields["sections"]:
        section["code_spans"] = tuple(tuple(span) for span in section["code_spans"])
        sections.append(Section(**section))
    return ParsedDocument(fields["title"], tuple(sections))


class CorpusStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(_SCHEMA)
            connection.execute(
                "INSERT OR IGNORE INTO corpus_state VALUES (1, ?, 0)", (uuid4().hex,)
            )

    @contextmanager
    def _connection(
        self, *, transaction: str | None = None
    ) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                if transaction is not None:
                    connection.execute(transaction)
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _version(connection: sqlite3.Connection) -> CatalogVersion:
        row = connection.execute(
            "SELECT catalog_id, revision FROM corpus_state WHERE singleton = 1"
        ).fetchone()
        return CatalogVersion(row[0], row[1])

    @contextmanager
    def read_version(self) -> Iterator[CatalogVersion]:
        """Pin the current revision against concurrent exclusive index refreshes."""
        with self._connection(transaction="BEGIN") as connection:
            yield self._version(connection)

    @contextmanager
    def indexing_snapshot(
        self,
    ) -> Iterator[tuple[CatalogVersion, Iterator[tuple[Chunk, str | None]]]]:
        """Hold the catalog stable while its derived index is being refreshed."""
        with self._connection(transaction="BEGIN EXCLUSIVE") as connection:
            rows = connection.execute(
                "SELECT c.metadata, json_extract(d.metadata, '$.source.domain') "
                "FROM chunks c JOIN documents d USING (document_id) ORDER BY c.chunk_id"
            )
            yield (
                self._version(connection),
                ((Chunk(**json.loads(metadata)), domain) for metadata, domain in rows),
            )

    def list_documents(self) -> tuple[Document, ...]:
        with self._connection() as connection:
            return tuple(
                _document(row[0])
                for row in connection.execute(
                    "SELECT metadata FROM documents ORDER BY document_id"
                )
            )

    def get(self, document_id: str) -> Document | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT metadata FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return _document(row[0]) if row else None

    def get_chunks(self, document_id: str) -> tuple[Chunk, ...]:
        with self._connection() as connection:
            return self._chunks(connection, document_id)

    @staticmethod
    def _chunks(connection: sqlite3.Connection, document_id: str) -> tuple[Chunk, ...]:
        return tuple(
            Chunk(**json.loads(row[0]))
            for row in connection.execute(
                "SELECT metadata FROM chunks WHERE document_id = ? ORDER BY position",
                (document_id,),
            )
        )

    def inspect(self, document_id: str) -> tuple[Document, tuple[Chunk, ...]]:
        with self._connection(transaction="BEGIN") as connection:
            row = connection.execute(
                "SELECT metadata FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if row is None:
                raise KeyError(document_id)
            return _document(row[0]), self._chunks(connection, document_id)

    def delete(self, document_id: str) -> bool:
        with self._connection(transaction="BEGIN IMMEDIATE") as connection:
            removed = (
                connection.execute(
                    "DELETE FROM documents WHERE document_id = ?", (document_id,)
                ).rowcount
                > 0
            )
            if removed:
                self._advance(connection)
            return removed

    @staticmethod
    def _advance(connection: sqlite3.Connection) -> None:
        connection.execute(
            "UPDATE corpus_state SET revision = revision + 1 WHERE singleton = 1"
        )

    def save(
        self,
        source: SourceSpec,
        sha256: str,
        parsed: ParsedDocument,
        config: ChunkConfig,
    ) -> IngestResult:
        with self._connection(transaction="BEGIN IMMEDIATE") as connection:
            return self._save(connection, source, sha256, parsed, config)

    def reindex(self, document_id: str, config: ChunkConfig) -> IngestResult:
        with self._connection(transaction="BEGIN IMMEDIATE") as connection:
            row = connection.execute(
                "SELECT metadata, parsed FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if row is None:
                raise KeyError(document_id)
            document = _document(row[0])
            return self._save(
                connection, document.source, document.sha256, _parsed(row[1]), config
            )

    def _save(
        self,
        connection: sqlite3.Connection,
        source: SourceSpec,
        sha256: str,
        parsed: ParsedDocument,
        config: ChunkConfig,
    ) -> IngestResult:
        document_id = source.document_id
        row = connection.execute(
            "SELECT metadata, parsed FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        existing = _document(row[0]) if row else None
        parsed_json = json.dumps(asdict(parsed))
        duplicates = tuple(
            row[0]
            for row in connection.execute(
                "SELECT document_id FROM documents WHERE sha256 = ? AND document_id != ? "
                "ORDER BY document_id",
                (sha256, document_id),
            )
        )
        if (
            existing
            and row
            and existing.sha256 == sha256
            and existing.source == source
            and existing.chunk_config == config
            and row[1] == parsed_json
        ):
            count = connection.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchone()[0]
            return IngestResult(existing, IngestStatus.UNCHANGED, count, duplicates)

        document = Document(
            document_id,
            source,
            source.title or parsed.title or source.filename,
            sha256,
            datetime.now(UTC).isoformat(),
            config,
            parsed.sha256,
        )
        connection.execute(
            """INSERT INTO documents(document_id, sha256, metadata, parsed) VALUES (?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                sha256 = excluded.sha256, metadata = excluded.metadata, parsed = excluded.parsed""",
            (document_id, sha256, json.dumps(asdict(document)), parsed_json),
        )
        connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        chunks = tuple(chunk_document(document, parsed))
        connection.executemany(
            "INSERT INTO chunks(chunk_id, document_id, position, metadata) VALUES (?, ?, ?, ?)",
            (
                (chunk.chunk_id, document_id, position, json.dumps(asdict(chunk)))
                for position, chunk in enumerate(chunks)
            ),
        )
        self._advance(connection)
        status = IngestStatus.UPDATED if existing else IngestStatus.CREATED
        return IngestResult(document, status, len(chunks), duplicates)
