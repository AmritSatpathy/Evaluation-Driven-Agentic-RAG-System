"""Versioned Qdrant collections derived from an ingestion catalog."""

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import islice

from qdrant_client import QdrantClient, models

from ..ingestion.models import Chunk
from ..ingestion.store import CatalogVersion, CorpusStore
from .embeddings import Distance, EmbeddingProvider, checked_vector
from .lexical import BM25_FIELD, BM25_INDEX, has_bm25_index

_VECTOR_NAME = "dense"
_DISTANCES = {
    Distance.COSINE: models.Distance.COSINE,
    Distance.DOT: models.Distance.DOT,
    Distance.EUCLIDEAN: models.Distance.EUCLID,
}
_PAYLOAD_FIELDS = {
    "document_id": models.PayloadSchemaType.KEYWORD,
    "source": models.PayloadSchemaType.KEYWORD,
    "version": models.PayloadSchemaType.KEYWORD,
    "domain": models.PayloadSchemaType.KEYWORD,
    "page": models.PayloadSchemaType.INTEGER,
}
_COLLECTION_SCHEMA = "dense-v1"
_HNSW_THRESHOLD_KIB = 10
_CHUNK_FIELDS = tuple(Chunk.__dataclass_fields__)


class IndexNotReady(RuntimeError):
    """The current catalog revision cannot be safely queried."""


@dataclass(frozen=True, slots=True)
class DenseFilter:
    document_id: str | None = None
    source: str | None = None
    version: str | None = None
    domain: str | None = None
    page: int | None = None

    def as_qdrant(self) -> models.Filter | None:
        conditions = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in asdict(self).items()
            if value is not None
        ]
        return models.Filter(must=conditions) if conditions else None


@dataclass(frozen=True, slots=True)
class DenseHit:
    chunk: Chunk
    score: float
    domain: str | None


def rank_scored_points(
    points: Sequence[models.ScoredPoint],
    *,
    higher_is_better: bool = True,
) -> list[DenseHit]:
    hits = []
    for point in points:
        payload = point.payload or {}
        if payload.get("chunk_id") != str(point.id) or any(
            key not in payload for key in _CHUNK_FIELDS
        ):
            raise IndexNotReady(
                "Qdrant returned incomplete or inconsistent source metadata"
            )
        hits.append(
            DenseHit(
                Chunk(**{key: payload[key] for key in _CHUNK_FIELDS}),
                point.score,
                payload.get("domain"),
            )
        )
    # Stabilize score ties within the returned candidate set.
    hits.sort(
        key=lambda hit: (
            -hit.score if higher_is_better else hit.score,
            hit.chunk.chunk_id,
        )
    )
    return hits


@dataclass(frozen=True, slots=True)
class SyncResult:
    collection: str
    catalog_revision: int
    corpus_fingerprint: str
    point_count: int
    upserted: int
    deleted: int


class QdrantDenseIndex:
    def __init__(
        self,
        store: CorpusStore,
        client: QdrantClient,
        embeddings: EmbeddingProvider,
        *,
        namespace: str = "rag",
        batch_size: int = 32,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", namespace) or batch_size < 1:
            raise ValueError(
                "Use a 1–32 character collection namespace and a positive batch size"
            )
        self.store = store
        self.client = client
        self.embeddings = embeddings
        self.batch_size = batch_size
        with store.read_version() as version:
            self.collection = (
                f"{namespace}_{_COLLECTION_SCHEMA}_{version.catalog_id}_"
                f"{embeddings.spec.fingerprint[:24]}"
            )

    def _metadata(self, version: CatalogVersion) -> dict[str, str]:
        return {
            "schema": _COLLECTION_SCHEMA,
            "catalog_id": version.catalog_id,
            "embedding_profile": self.embeddings.spec.fingerprint,
        }

    def _owned_info(self, version: CatalogVersion) -> models.CollectionInfo:
        info = self.client.get_collection(self.collection)
        metadata = info.config.metadata or {}
        vectors = info.config.params.vectors
        spec = self.embeddings.spec
        params = vectors.get(_VECTOR_NAME) if isinstance(vectors, dict) else None
        if (
            any(
                metadata.get(key) != val for key, val in self._metadata(version).items()
            )
            or params is None
            or params.size != spec.dimension
            or params.distance != _DISTANCES[spec.distance]
        ):
            raise IndexNotReady(
                "Qdrant collection metadata or vector configuration is incompatible"
            )
        return info

    def _existing_hashes(self) -> dict[str, str | None]:
        hashes = {}
        offset = None
        while True:
            rows, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                with_payload=["content_hash"],
                with_vectors=False,
            )
            hashes.update(
                (str(row.id), (row.payload or {}).get("content_hash")) for row in rows
            )
            if offset is None:
                return hashes

    def _upsert(self, batch: list[dict[str, object]]) -> int:
        texts = [str(payload["text"]) for payload in batch]
        vectors = self.embeddings.embed_documents(texts)
        if len(vectors) != len(batch):
            raise ValueError(
                "Embedding provider returned the wrong number of document vectors"
            )
        points = [
            models.PointStruct(
                id=str(payload["chunk_id"]),
                payload=payload,
                vector={_VECTOR_NAME: checked_vector(vector, self.embeddings.spec)},
            )
            for payload, vector in zip(batch, vectors, strict=True)
        ]
        result = self.client.upsert(self.collection, points=points, wait=True)
        if result.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError(f"Qdrant upsert did not complete: {result.status}")
        return len(points)

    def sync(self, *, enable_bm25: bool = False) -> SyncResult:
        with self.store.indexing_snapshot() as (version, rows):
            if not self.client.collection_exists(self.collection):
                spec = self.embeddings.spec
                self.client.create_collection(
                    self.collection,
                    vectors_config={
                        _VECTOR_NAME: models.VectorParams(
                            size=spec.dimension,
                            distance=_DISTANCES[spec.distance],
                        )
                    },
                    hnsw_config=models.HnswConfigDiff(
                        full_scan_threshold=_HNSW_THRESHOLD_KIB
                    ),
                    optimizers_config=models.OptimizersConfigDiff(
                        indexing_threshold=_HNSW_THRESHOLD_KIB,
                        default_segment_number=1,
                    ),
                    metadata=self._metadata(version),
                )
            info = self._owned_info(version)
            if enable_bm25 and not has_bm25_index(info):
                self.client.create_payload_index(
                    self.collection,
                    BM25_FIELD,
                    BM25_INDEX,
                    wait=True,
                )
                if not has_bm25_index(self._owned_info(version)):
                    raise IndexNotReady(
                        "Native BM25 indexing requires Qdrant server 1.20 or newer"
                    )
            metadata = info.config.metadata or {}
            fingerprint = metadata.get("corpus_fingerprint")
            if (
                metadata.get("state") == "ready"
                and metadata.get("revision") == version.revision
                and isinstance(fingerprint, str)
                and info.points_count == metadata.get("point_count")
            ):
                return SyncResult(
                    self.collection,
                    version.revision,
                    fingerprint,
                    int(metadata["point_count"]),
                    0,
                    0,
                )

            self._update_metadata({"state": "syncing"})
            for field, schema in _PAYLOAD_FIELDS.items():
                if field not in info.payload_schema:
                    self.client.create_payload_index(
                        self.collection, field, schema, wait=True
                    )

            existing = self._existing_hashes()
            corpus_hash = hashlib.sha256()
            batch = []
            upserted = point_count = 0
            for chunk, domain in rows:
                payload = {**asdict(chunk), "domain": domain}
                encoded = json.dumps(
                    payload, sort_keys=True, separators=(",", ":")
                ).encode()
                digest = hashlib.sha256(encoded).hexdigest()
                corpus_hash.update(bytes.fromhex(digest))
                point_count += 1
                if existing.pop(chunk.chunk_id, None) != digest:
                    batch.append({**payload, "content_hash": digest})
                    if len(batch) == self.batch_size:
                        upserted += self._upsert(batch)
                        batch.clear()
            if batch:
                upserted += self._upsert(batch)

            remaining = iter(sorted(existing))
            while stale := list(islice(remaining, self.batch_size)):
                result = self.client.delete(self.collection, stale, wait=True)
                if result.status != models.UpdateStatus.COMPLETED:
                    raise RuntimeError(
                        f"Qdrant delete did not complete: {result.status}"
                    )

            # Count the visible points after acknowledged writes before making the revision searchable.
            if self.client.count(self.collection, exact=True).count != point_count:
                raise IndexNotReady(
                    "Qdrant point count differs from the catalog after synchronization"
                )
            fingerprint = corpus_hash.hexdigest()
            self._update_metadata(
                {
                    "state": "ready",
                    "revision": version.revision,
                    "point_count": point_count,
                    "corpus_fingerprint": fingerprint,
                }
            )
            return SyncResult(
                self.collection,
                version.revision,
                fingerprint,
                point_count,
                upserted,
                len(existing),
            )

    def _update_metadata(self, metadata: dict[str, str | int]) -> None:
        if not self.client.update_collection(self.collection, metadata=metadata):
            raise IndexNotReady("Qdrant rejected a collection metadata update")

    @contextmanager
    def ready_collection(self) -> Iterator[models.CollectionInfo]:
        with self.store.read_version() as version:
            if not self.client.collection_exists(self.collection):
                raise IndexNotReady(
                    "Dense index does not exist. Synchronize the catalog first."
                )
            info = self._owned_info(version)
            metadata = info.config.metadata or {}
            if (
                metadata.get("state") != "ready"
                or metadata.get("revision") != version.revision
                or info.points_count != metadata.get("point_count")
            ):
                raise IndexNotReady(
                    "Dense index is stale or incomplete. Synchronize the catalog first."
                )
            yield info

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        filters: DenseFilter | None = None,
        exact: bool = False,
        hnsw_ef: int = 64,
    ) -> list[DenseHit]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        with self.ready_collection():
            vector = self.embeddings.embed_query(query)
            return self._query(
                vector, limit=limit, filters=filters, exact=exact, hnsw_ef=hnsw_ef
            )

    def _query(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: DenseFilter | None,
        exact: bool,
        hnsw_ef: int,
    ) -> list[DenseHit]:
        if limit < 1 or hnsw_ef < 1:
            raise ValueError("Search limit and HNSW candidate size must be positive")
        points = self.client.query_points(
            self.collection,
            query=checked_vector(vector, self.embeddings.spec),
            using=_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            query_filter=filters.as_qdrant() if filters is not None else None,
            search_params=models.SearchParams(
                exact=exact, hnsw_ef=None if exact else hnsw_ef
            ),
        ).points
        return rank_scored_points(
            points, higher_is_better=self.embeddings.spec.distance != Distance.EUCLIDEAN
        )
