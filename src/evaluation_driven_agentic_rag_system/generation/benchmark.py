"""Matched shortlist reranking comparison against authored passage anchors."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from qdrant_client import models

from ..ingestion.sources import load_manifest
from ..retrieval.benchmark import SearchTimings
from ..retrieval.hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode
from ..retrieval.rerank import FastEmbedReranker, RerankStatus, rerank_candidates


@dataclass(frozen=True, slots=True)
class PassageCase:
    case_id: str
    query: str
    document_id: str
    anchor: str


@dataclass(frozen=True, slots=True)
class PassageCases:
    cases: tuple[PassageCase, ...]
    sha256: str


def load_cases(path: Path, manifest: Path) -> PassageCases:
    filenames = {
        entry.filename: entry.source.document_id for entry in load_manifest(manifest)
    }
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = (
        data.get("cases")
        if isinstance(data, dict) and data.get("schema_version") == 1
        else None
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a version 1 benchmark file with passage cases")
    cases = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Each passage case must be an object")
        case_id, query, source, anchor = (
            row.get(key) for key in ("id", "query", "source", "anchor")
        )
        if not all(
            isinstance(value, str) and value.strip()
            for value in (case_id, query, source, anchor)
        ):
            raise ValueError(
                "Passage cases require id, query, source and anchor strings"
            )
        if source not in filenames:
            raise ValueError(f"Unknown passage source in case {case_id}")
        cases.append(PassageCase(case_id, query, filenames[source], _normalize(anchor)))
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Passage case IDs must be unique")
    return PassageCases(tuple(cases), sha256(raw).hexdigest())


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _reciprocal_rank(ranked: list[str], relevant: set[str], limit: int) -> float:
    return next(
        (1 / rank for rank, key in enumerate(ranked[:limit], 1) if key in relevant), 0.0
    )


@dataclass(frozen=True, slots=True)
class RerankArm:
    before_hit_at_k: float
    after_hit_at_k: float
    before_mrr_at_k: float
    after_mrr_at_k: float
    retrieval: SearchTimings
    added_reranking: SearchTimings
    reciprocal_ranks_by_case: dict[str, tuple[float, float]]


@dataclass(frozen=True, slots=True)
class RerankComparison:
    corpus_fingerprint: str
    embedding_profile: str
    cross_encoder: str
    cross_encoder_fingerprint: str | None
    case_set_sha256: str
    seed: int
    repeats: int
    queries: int
    limit: int
    retrieval_config: RetrievalConfig
    arms: dict[RetrievalMode, RerankArm]


def _relevant_chunks(
    retriever: QdrantRetriever, cases: tuple[PassageCase, ...]
) -> dict[str, set[str]]:
    index = retriever.index
    sources = {}
    for document_id in sorted({case.document_id for case in cases}):
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )
        offset = None
        passages = []
        while True:
            points, offset = index.client.scroll(
                index.collection,
                scroll_filter=query_filter,
                offset=offset,
                limit=128,
                with_payload=["text"],
                with_vectors=False,
            )
            passages.extend(
                (str(point.id), _normalize(point.payload["text"])) for point in points
            )
            if offset is None:
                break
        sources[document_id] = passages
    relevant = {
        case.case_id: {
            key for key, text in sources[case.document_id] if case.anchor in text
        }
        for case in cases
    }
    for name, matches in relevant.items():
        if not matches:
            raise ValueError(
                f"No indexed chunk contains the passage anchor in case {name}"
            )
    return relevant


def compare_reranking(
    retriever: QdrantRetriever,
    reranker: FastEmbedReranker,
    dataset: PassageCases,
    config: RetrievalConfig,
    *,
    limit: int,
    repeats: int,
    seed: int,
) -> RerankComparison:
    if (
        not 1 <= limit <= config.limit
        or repeats < 1
        or config.group_by_document
        or not dataset.cases
    ):
        raise ValueError(
            "Reranking comparison requires passage candidates, cases and a valid cutoff"
        )
    modes = (RetrievalMode.DENSE, RetrievalMode.HYBRID)
    with retriever.index.ready_collection() as info:
        relevant = _relevant_chunks(retriever, dataset.cases)
        metadata = info.config.metadata or {}

        def trial(
            case: PassageCase, mode: RetrievalMode
        ) -> tuple[list[str], list[str], float, float]:
            start = perf_counter()
            raw = retriever._search(case.query, mode, config, None, info)
            retrieval_ms = (perf_counter() - start) * 1000
            ranked = rerank_candidates(case.query, raw, reranker)
            if ranked.status != RerankStatus.APPLIED:
                raise ValueError(
                    f"Reranker could not score case {case.case_id}: {ranked.failure}"
                )
            return (
                [hit.chunk.chunk_id for hit in raw],
                [entry.hit.chunk.chunk_id for entry in ranked.evidence],
                retrieval_ms,
                ranked.latency_ms,
            )

        for case in dataset.cases:
            for mode in modes:
                trial(case, mode)

        rng = Random(seed)
        rankings: dict[RetrievalMode, dict[str, tuple[float, float]]] = {
            mode: {} for mode in modes
        }
        retrieval: dict[RetrievalMode, list[float]] = {mode: [] for mode in modes}
        reranking: dict[RetrievalMode, list[float]] = {mode: [] for mode in modes}
        for _ in range(repeats):
            for case in rng.sample(dataset.cases, len(dataset.cases)):
                for mode in rng.sample(modes, len(modes)):
                    before, after, retrieve_ms, rerank_ms = trial(case, mode)
                    labels = relevant[case.case_id]
                    rankings[mode].setdefault(
                        case.case_id,
                        (
                            _reciprocal_rank(before, labels, limit),
                            _reciprocal_rank(after, labels, limit),
                        ),
                    )
                    retrieval[mode].append(retrieve_ms)
                    reranking[mode].append(rerank_ms)

        arms = {
            mode: RerankArm(
                fmean(before > 0 for before, _ in ranks.values()),
                fmean(after > 0 for _, after in ranks.values()),
                fmean(before for before, _ in ranks.values()),
                fmean(after for _, after in ranks.values()),
                SearchTimings.summarize(retrieval[mode]),
                SearchTimings.summarize(reranking[mode]),
                ranks,
            )
            for mode, ranks in rankings.items()
        }
        return RerankComparison(
            str(metadata["corpus_fingerprint"]),
            retriever.index.embeddings.spec.fingerprint,
            reranker.model_id,
            reranker.fingerprint,
            dataset.sha256,
            seed,
            repeats,
            len(dataset.cases),
            limit,
            config,
            arms,
        )
