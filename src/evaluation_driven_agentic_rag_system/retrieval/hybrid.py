"""BM25, dense and hybrid ranking over one synchronized Qdrant collection."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from qdrant_client import models

from ..ingestion.models import Chunk
from ..observability.tracing import span
from .dense import (
    DenseFilter,
    DenseHit,
    IndexNotReady,
    QdrantDenseIndex,
    rank_scored_points,
)
from .fusion import reciprocal_rank_fusion
from .lexical import BM25_FIELD, Bm25Config, has_bm25_index


class RetrievalMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    limit: int = 10
    candidate_limit: int = 40
    group_by_document: bool = False
    exact: bool = False
    hnsw_ef: int = 64
    bm25: Bm25Config = field(default_factory=Bm25Config)
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= self.candidate_limit or self.hnsw_ef < 1:
            raise ValueError(
                "Require 1 <= limit <= candidate limit and positive hnsw_ef"
            )
        if (
            self.rrf_k < 0
            or self.bm25_weight <= 0
            or self.dense_weight <= 0
            or not isfinite(self.bm25_weight + self.dense_weight)
        ):
            raise ValueError("RRF requires k >= 0 and finite positive weights")


@dataclass(frozen=True, slots=True)
class RankContribution:
    rank: int
    score: float
    chunk_id: str


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    chunk: Chunk
    score: float
    domain: str | None
    bm25: RankContribution | None
    dense: RankContribution | None


def _unique(hits: Sequence[DenseHit], by_document: bool) -> dict[str, DenseHit]:
    results = {}
    for hit in hits:
        key = hit.chunk.document_id if by_document else hit.chunk.chunk_id
        results.setdefault(key, hit)
    return results


def _ranked(hits: dict[str, DenseHit]) -> dict[str, RankContribution]:
    return {
        key: RankContribution(rank, hit.score, hit.chunk.chunk_id)
        for rank, (key, hit) in enumerate(hits.items(), start=1)
    }


def assemble_hits(
    bm25_hits: Sequence[DenseHit],
    dense_hits: Sequence[DenseHit],
    mode: RetrievalMode,
    config: RetrievalConfig,
) -> list[RetrievalHit]:
    lexical = _unique(bm25_hits, config.group_by_document)
    semantic = _unique(dense_hits, config.group_by_document)
    bm25_ranks, dense_ranks = _ranked(lexical), _ranked(semantic)
    if mode == RetrievalMode.HYBRID:
        ordered = [
            (entry.key, entry.score)
            for entry in reciprocal_rank_fusion(
                (tuple(lexical), tuple(semantic)),
                k=config.rrf_k,
                weights=(config.bm25_weight, config.dense_weight),
            )
        ]
    else:
        selected = lexical if mode == RetrievalMode.BM25 else semantic
        ordered = [(key, hit.score) for key, hit in selected.items()]

    result = []
    for key, score in ordered[: config.limit]:
        representatives = [
            (ranks[key].rank, hits[key].chunk.chunk_id, hits[key])
            for hits, ranks in ((lexical, bm25_ranks), (semantic, dense_ranks))
            if key in hits
        ]
        best = min(representatives, key=lambda item: item[:2])[2]
        result.append(
            RetrievalHit(
                best.chunk,
                score,
                best.domain,
                bm25_ranks.get(key),
                dense_ranks.get(key),
            )
        )
    return result


class QdrantRetriever:
    def __init__(self, index: QdrantDenseIndex) -> None:
        self.index = index

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        config: RetrievalConfig = RetrievalConfig(),
        filters: DenseFilter | None = None,
    ) -> list[RetrievalHit]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        with self.index.ready_collection() as info:
            return self._search(query, RetrievalMode(mode), config, filters, info)

    def _search(
        self,
        query: str,
        mode: RetrievalMode,
        config: RetrievalConfig,
        filters: DenseFilter | None,
        info: models.CollectionInfo,
    ) -> list[RetrievalHit]:
        lexical = []
        semantic = []
        if mode != RetrievalMode.DENSE:
            if not has_bm25_index(info):
                raise IndexNotReady(
                    "The scored code-tokenized text index is missing or incompatible. Run retrieval-index."
                )
            with span("qdrant_bm25", kind="retriever") as observed:
                points = self.index.client.query_points(
                    self.index.collection,
                    query=config.bm25.query(query),
                    using=BM25_FIELD,
                    limit=config.candidate_limit,
                    query_filter=filters.as_qdrant() if filters is not None else None,
                    with_payload=True,
                ).points
                if observed:
                    observed.note(retrieved_chunks=len(points))
            lexical = rank_scored_points(points)
        if mode != RetrievalMode.BM25:
            with span("embed_query", kind="embedding") as observed:
                vector = self.index.embeddings.embed_query(query)
                if observed:
                    observed.note(model=self.index.embeddings.spec.model)
            with span("qdrant_dense", kind="retriever") as observed:
                semantic = self.index._query(
                    vector,
                    limit=config.candidate_limit,
                    filters=filters,
                    exact=config.exact,
                    hnsw_ef=config.hnsw_ef,
                )
                if observed:
                    observed.note(retrieved_chunks=len(semantic))
        if mode == RetrievalMode.HYBRID:
            with span("rank_fusion") as observed:
                results = assemble_hits(lexical, semantic, mode, config)
                if observed:
                    observed.note(retrieved_chunks=len(results))
                return results
        return assemble_hits(lexical, semantic, mode, config)
