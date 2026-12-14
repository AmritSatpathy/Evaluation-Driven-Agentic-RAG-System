"""Read operator-approved local files and manifest-pinned HTTPS documents."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .models import ChunkConfig, DocumentFormat, IngestResult, SourceSpec, content_hash
from .parsers import parse_document
from .store import CorpusStore

DEFAULT_MAX_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    filename: str
    source: SourceSpec

    def __post_init__(self) -> None:
        if (
            not isinstance(self.filename, str)
            or not self.filename
            or self.filename in {".", ".."}
            or Path(self.filename).name != self.filename
            or "\\" in self.filename
            or "\x00" in self.filename
        ):
            raise ValueError("Snapshot filename must be a simple filename")
        url = urlsplit(self.source.source)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.port not in {None, 443}
            or url.fragment
            or any(ord(char) <= 32 for char in self.source.source)
        ):
            raise ValueError(
                "Manifest sources must be HTTPS URLs without credentials or fragments"
            )
        if (
            self.source.expected_sha256 is None
            and self.source.expected_normalized_sha256 is None
        ):
            raise ValueError("Manifest sources require a raw or normalized SHA-256 pin")


def load_manifest(path: Path) -> tuple[ManifestEntry, ...]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Unsupported corpus manifest schema")
    documents = value.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus manifest must contain a non-empty documents array")
    entries = []
    for item in documents:
        if not isinstance(item, dict) or not all(
            isinstance(field, str) for field in item.values()
        ):
            raise ValueError("Manifest document entries must contain string fields")
        fields = item.copy()
        filename = fields.pop("filename")
        entries.append(ManifestEntry(filename, SourceSpec(**fields)))
    if len({entry.filename for entry in entries}) != len(entries) or len(
        {entry.source.document_id for entry in entries}
    ) != len(entries):
        raise ValueError("Manifest contains repeated snapshot names or document IDs")
    return tuple(entries)


class _RejectRedirects(HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):
        fp.close()
        raise ValueError("Document source redirected; approve the final URL explicitly")

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class DocumentIngestion:
    def __init__(
        self,
        store: CorpusStore,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        timeout: float = 15,
    ) -> None:
        if max_bytes < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                "Source size and timeout limits must be positive and finite"
            )
        self.store = store
        self.max_bytes = max_bytes
        self.timeout = timeout

    def _checked_bytes(self, data: bytes) -> bytes:
        if len(data) > self.max_bytes:
            raise ValueError(f"Document exceeds {self.max_bytes} byte limit")
        return data

    def _read_file(self, path: Path) -> bytes:
        if not path.is_file():
            raise ValueError("Document path must be a regular file")
        with path.open("rb") as handle:
            return self._checked_bytes(handle.read(self.max_bytes + 1))

    def _download(self, entry: ManifestEntry) -> bytes:
        opener = build_opener(ProxyHandler({}), _RejectRedirects())
        request = Request(
            entry.source.source,
            headers={
                "User-Agent": "evaluation-driven-agentic-rag/0.1",
                "Accept-Encoding": "identity",
            },
        )
        try:
            with opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise ValueError(f"Expected HTTP 200, received {response.status}")
                return self._checked_bytes(response.read(self.max_bytes + 1))
        except HTTPError as exc:
            exc.close()
            raise ValueError(f"Document source returned HTTP {exc.code}") from exc

    def _ingest(
        self, source: SourceSpec, raw: bytes, config: ChunkConfig
    ) -> IngestResult:
        sha256 = content_hash(raw)
        if source.expected_sha256 is not None and sha256 != source.expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {source.filename!r}")
        parsed = parse_document(raw, source.format)
        expected_normalized = source.expected_normalized_sha256
        if expected_normalized is not None and parsed.sha256 != expected_normalized:
            raise ValueError(f"Normalized SHA-256 mismatch for {source.filename!r}")
        return self.store.save(source, sha256, parsed, config)

    def ingest_file(
        self, path: Path, version: str, config: ChunkConfig
    ) -> IngestResult:
        source = SourceSpec(
            path.resolve().as_posix(), version, DocumentFormat.from_name(path.name)
        )
        return self._ingest(source, self._read_file(path), config)

    def ingest_bytes(
        self, source: SourceSpec, data: bytes, config: ChunkConfig
    ) -> IngestResult:
        return self._ingest(source, self._checked_bytes(data), config)

    def ingest_approved(
        self,
        entry: ManifestEntry,
        config: ChunkConfig,
        *,
        snapshot_dir: Path | None = None,
        save_snapshot: Path | None = None,
    ) -> IngestResult:
        if snapshot_dir is not None and save_snapshot is not None:
            raise ValueError("Choose either reading or saving a snapshot")
        raw = (
            self._read_file(snapshot_dir / entry.filename)
            if snapshot_dir is not None
            else self._download(entry)
        )
        result = self._ingest(entry.source, raw, config)
        if save_snapshot is not None:
            save_snapshot.mkdir(parents=True, exist_ok=True)
            (save_snapshot / entry.filename).write_bytes(raw)
        return result
