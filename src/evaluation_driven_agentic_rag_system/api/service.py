"""Own the shared catalog, retrieval, model and graph resources."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from uuid import UUID

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ..generation.providers import OllamaGenerator
from ..ingestion.models import ChunkConfig, Document, DocumentFormat, SourceSpec
from ..ingestion.sources import DocumentIngestion
from ..ingestion.store import CorpusStore
from ..observability.tracing import Telemetry
from ..retrieval.dense import IndexNotReady, QdrantDenseIndex, has_bm25_index
from ..retrieval.embeddings import FastEmbedProvider
from ..retrieval.hybrid import QdrantRetriever
from ..workflow.budget import WorkflowLimits
from ..workflow.graph import AgenticRAG, WorkflowConfig, WorkflowResult
from .schemas import MAX_DOCUMENT_BYTES, DocumentInfo, DocumentInput
from .settings import Settings

_DEPENDENCY_ERRORS = (
    IndexNotReady,
    ResponseHandlingException,
    UnexpectedResponse,
    sqlite3.Error,
)


class ServiceUnavailable(RuntimeError):
    pass


class InvalidDocument(ValueError):
    pass


def _info(document: Document) -> DocumentInfo:
    return DocumentInfo(
        document_id=UUID(document.document_id),
        title=document.title,
        version=document.source.version,
        domain=document.source.domain,
    )


@dataclass(slots=True)
class ServingEngine:
    ingestion: DocumentIngestion
    index: QdrantDenseIndex
    ollama: httpx.Client
    model: str
    graph: AgenticRAG
    workflow: WorkflowConfig

    def query(self, text: str) -> WorkflowResult:
        return self.graph.invoke(text, config=self.workflow)

    def ready(self) -> bool:
        try:
            with self.index.ready_collection() as info:
                if not has_bm25_index(info):
                    return False
            response = self.ollama.get("api/tags")
            response.raise_for_status()
            found = response.json()["models"]
            name = (
                self.model
                if ":" in self.model.rsplit("/", 1)[-1]
                else f"{self.model}:latest"
            )
            return any(row.get("name") == name for row in found)
        except (
            *_DEPENDENCY_ERRORS,
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            return False

    def sync(self) -> dict[str, int]:
        try:
            result = self.index.sync(enable_bm25=True)
        except (*_DEPENDENCY_ERRORS, RuntimeError):
            raise ServiceUnavailable("index_sync_failed") from None
        return {"revision": result.catalog_revision, "point_count": result.point_count}

    def documents(self) -> list[DocumentInfo]:
        try:
            return [
                _info(document) for document in self.ingestion.store.list_documents()
            ]
        except sqlite3.Error:
            raise ServiceUnavailable("catalog_unavailable") from None

    def upsert(self, document: DocumentInput) -> dict:
        source = SourceSpec(
            f"admin/{document.key}",
            document.version,
            DocumentFormat(document.format),
            title=document.title,
            domain=document.domain,
        )
        try:
            result = self.ingestion.ingest_bytes(
                source, document.text.encode("utf-8"), ChunkConfig()
            )
        except sqlite3.Error:
            raise ServiceUnavailable("catalog_unavailable") from None
        except ValueError:
            raise InvalidDocument from None
        return {
            "document": _info(result.document).model_dump(mode="json"),
            "status": result.status,
            "chunks": result.chunk_count,
            **self.sync(),
        }

    def delete(self, document_id: UUID) -> dict:
        try:
            removed = self.ingestion.store.delete(str(document_id))
        except sqlite3.Error:
            raise ServiceUnavailable("catalog_unavailable") from None
        return {"deleted": removed, **self.sync()}


@contextmanager
def open_engine(settings: Settings) -> Iterator[ServingEngine]:
    with ExitStack() as resources:
        store = CorpusStore(settings.database)
        embeddings = FastEmbedProvider(settings.embeddings)
        qdrant = resources.enter_context(
            closing(
                QdrantClient(
                    url=settings.qdrant_url,
                    api_key=os.getenv("RAG_QDRANT_API_KEY"),
                    timeout=settings.dependency_timeout,
                    check_compatibility=False,
                )
            )
        )
        chat = resources.enter_context(
            httpx.Client(
                base_url=settings.ollama_url.rstrip("/") + "/",
                timeout=settings.dependency_timeout,
                trust_env=False,
            )
        )
        provider = OllamaGenerator(chat, settings.model, timeout=settings.query_timeout)
        index = QdrantDenseIndex(
            store, qdrant, embeddings, namespace=settings.namespace
        )
        telemetry = Telemetry(settings.trace_log) if settings.trace_log else None
        graph = AgenticRAG(
            QdrantRetriever(index),
            provider,
            telemetry=telemetry,
            workers=settings.concurrency,
        )
        resources.callback(graph.close, wait=True)
        yield ServingEngine(
            DocumentIngestion(store, max_bytes=MAX_DOCUMENT_BYTES),
            index,
            chat,
            settings.model,
            graph,
            WorkflowConfig(
                limits=WorkflowLimits(max_duration_seconds=settings.query_timeout)
            ),
        )
