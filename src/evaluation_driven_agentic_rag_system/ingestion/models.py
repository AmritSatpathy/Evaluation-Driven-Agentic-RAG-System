"""Inputs and outputs shared by the ingestion stages."""

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5


class DocumentFormat(StrEnum):
    MARKDOWN = "markdown"
    HTML = "html"
    PDF = "pdf"
    TEXT = "text"

    @classmethod
    def from_name(cls, name: str) -> "DocumentFormat":
        suffix = PurePosixPath(name).suffix.lower()
        formats = {
            ".md": cls.MARKDOWN,
            ".markdown": cls.MARKDOWN,
            ".html": cls.HTML,
            ".htm": cls.HTML,
            ".pdf": cls.PDF,
            ".txt": cls.TEXT,
        }
        if suffix not in formats:
            raise ValueError(f"Unsupported document extension {suffix!r}")
        return formats[suffix]


class ChunkStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    HEADING = "heading"
    TOKEN = "token"


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    strategy: ChunkStrategy = ChunkStrategy.HEADING
    size: int = 1200
    overlap: int = 160

    def __post_init__(self) -> None:
        object.__setattr__(self, "strategy", ChunkStrategy(self.strategy))
        if self.size < 1 or not 0 <= self.overlap < self.size:
            raise ValueError("Chunk size must be positive and overlap must be smaller")

    @classmethod
    def for_strategy(
        cls,
        strategy: ChunkStrategy,
        size: int | None = None,
        overlap: int | None = None,
    ) -> "ChunkConfig":
        """Use a unit-appropriate default without changing explicit values."""
        strategy = ChunkStrategy(strategy)
        if size is None:
            size = 256 if strategy == ChunkStrategy.TOKEN else 1200
        if overlap is None:
            overlap = min(32 if strategy == ChunkStrategy.TOKEN else 160, size // 4)
        return cls(strategy, size, overlap)


def stable_id(*parts: str | int) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps(parts, separators=(",", ":"))))


@dataclass(frozen=True, slots=True)
class SourceSpec:
    source: str
    version: str
    format: DocumentFormat
    title: str | None = None
    domain: str | None = None
    license_url: str | None = None
    expected_sha256: str | None = None
    expected_normalized_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "format", DocumentFormat(self.format))
        if not self.source.strip() or not self.version.strip():
            raise ValueError("Source and version are required")
        for digest in (self.expected_sha256, self.expected_normalized_sha256):
            if digest is not None and (
                len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(
                    "Expected SHA-256 must contain 64 lowercase hex digits"
                )
        if (
            self.expected_normalized_sha256 is not None
            and self.format != DocumentFormat.HTML
        ):
            raise ValueError("Normalized SHA-256 pinning is supported for HTML sources")

    @property
    def document_id(self) -> str:
        return stable_id("document", self.source, self.version)

    @property
    def filename(self) -> str:
        if self.source.startswith("https://"):
            return PurePosixPath(urlsplit(self.source).path).name
        return PurePosixPath(self.source).name


@dataclass(frozen=True, slots=True)
class Section:
    text: str
    start: int
    heading: str | None = None
    page: int | None = None
    code_spans: tuple[tuple[int, int], ...] = ()

    @property
    def end(self) -> int:
        return self.start + len(self.text)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    title: str | None
    sections: tuple[Section, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(section.text for section in self.sections)

    @property
    def sha256(self) -> str:
        record = {"schema": "normalized-v1", **asdict(self)}
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return content_hash(canonical)


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    source: SourceSpec
    title: str
    sha256: str
    ingested_at: str
    chunk_config: ChunkConfig
    normalized_sha256: str


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    parent_id: str
    source: str
    version: str
    title: str
    text: str
    char_start: int
    char_end: int
    heading: str | None
    page: int | None
    oversized: bool


class IngestStatus(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class IngestResult:
    document: Document
    status: IngestStatus
    chunk_count: int
    duplicate_document_ids: tuple[str, ...]


def content_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
