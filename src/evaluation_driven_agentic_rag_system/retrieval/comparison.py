"""Seeded, paired document-relevance comparison for the three M3 arms."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import log2
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from qdrant_client import models

from ..ingestion.sources import load_manifest
from .benchmark import SearchTimings
from .hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode


@dataclass(frozen=True, slots=True)
class RelevanceCase:
    case_id: str
    query: str
    relevant_documents: frozenset[str]


def load_relevance_cases(path: Path, manifest: Path) -> list[RelevanceCase]:
    known = {
        entry.filename: entry.source.document_id for entry in load_manifest(manifest)
    }
    data = json.loads(path.read_text(encoding="utf-8"))
    items = (
        data.get("cases")
        if isinstance(data, dict) and data.get("schema_version") == 1
        else None
    )
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a version 1 relevance file with nonempty cases")
    cases = []
    for item in items:
        if not isinstance(item, dict):
            raise TypeError("Each relevance case must be an object")
        case_id, query, labels = (
            item.get("id"),
            item.get("query"),
            item.get("relevant_sources"),
        )
        if (
            not isinstance(case_id, str)
            or not case_id.strip()
            or not isinstance(query, str)
            or not query.strip()
            or not isinstance(labels, list)
            or not labels
            or any(not isinstance(label, str) or label not in known for label in labels)
        ):
            raise ValueError(
                f"Invalid query or source labels in relevance case {case_id!r}"
            )
        cases.append(
            RelevanceCase(case_id, query, frozenset(known[label] for label in labels))
        )
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Relevance case IDs must be unique")
    return cases


@dataclass(frozen=True, slots=True)
class CaseMetrics:
    recall: float
    reciprocal_rank: float
    ndcg: float
    all_relevant: bool


def document_metrics(
    ranked: Sequence[str],
    relevant: frozenset[str],
    limit: int,
) -> CaseMetrics:
    if not relevant or limit < 1:
        raise ValueError("Document relevance needs labels and a positive cutoff")
    distinct = list(dict.fromkeys(ranked))[:limit]
    relevant_ranks = [
        rank for rank, doc in enumerate(distinct, start=1) if doc in relevant
    ]
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(limit, len(relevant)) + 1))
    return CaseMetrics(
        recall=len(relevant_ranks) / len(relevant),
        reciprocal_rank=1 / relevant_ranks[0] if relevant_ranks else 0.0,
        ndcg=sum(1 / log2(rank + 1) for rank in relevant_ranks) / ideal,
        all_relevant=len(relevant_ranks) == len(relevant),
    )


@dataclass(frozen=True, slots=True)
class ArmSummary:
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    all_relevant_at_k: float
    warm_latency: SearchTimings
    measured_requests: int
    ranking_changes_after_first: int


@dataclass(frozen=True, slots=True)
class DocumentComparison:
    collection: str
    corpus_fingerprint: str
    embedding_profile: str
    point_count: int
    config: RetrievalConfig
    seed: int
    repeats: int
    query_count: int
    relevance_file_sha256: str
    modes: dict[RetrievalMode, ArmSummary]
    ranked_documents_by_case: dict[str, dict[RetrievalMode, tuple[str, ...]]]


def compare_retrievers(
    retriever: QdrantRetriever,
    cases: Sequence[RelevanceCase],
    config: RetrievalConfig,
    *,
    seed: int = 42,
    repeats: int = 3,
    relevance_file_sha256: str = "",
) -> DocumentComparison:
    if not cases or repeats < 1 or not config.group_by_document:
        raise ValueError(
            "Document comparison requires cases, repeats >= 1 and document grouping"
        )

    index = retriever.index
    modes = tuple(RetrievalMode)
    with index.ready_collection() as info:
        metadata = info.config.metadata or {}
        for document in sorted(
            set().union(*(case.relevant_documents for case in cases))
        ):
            match = models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document),
            )
            if not index.client.count(
                index.collection,
                count_filter=models.Filter(must=[match]),
                exact=True,
            ).count:
                raise ValueError(
                    f"Labelled document is absent from the indexed corpus: {document}"
                )

        for case in cases:
            for mode in modes:
                retriever._search(case.query, mode, config, None, info)

        rng = Random(seed)
        timings: dict[RetrievalMode, list[float]] = {mode: [] for mode in modes}
        rankings: dict[str, dict[RetrievalMode, tuple[str, ...]]] = {
            case.case_id: {} for case in cases
        }
        changes = dict.fromkeys(modes, 0)
        for _ in range(repeats):
            for case in rng.sample(list(cases), len(cases)):
                for mode in rng.sample(modes, len(modes)):
                    before = perf_counter()
                    hits = retriever._search(case.query, mode, config, None, info)
                    timings[mode].append((perf_counter() - before) * 1000)
                    ids = tuple(hit.chunk.document_id for hit in hits)
                    first = rankings[case.case_id].setdefault(mode, ids)
                    changes[mode] += first != ids

        summaries = {}
        for mode in modes:
            scores = [
                document_metrics(
                    rankings[case.case_id][mode], case.relevant_documents, config.limit
                )
                for case in cases
            ]
            samples = timings[mode]
            summaries[mode] = ArmSummary(
                fmean(score.recall for score in scores),
                fmean(score.reciprocal_rank for score in scores),
                fmean(score.ndcg for score in scores),
                fmean(score.all_relevant for score in scores),
                SearchTimings.summarize(samples),
                len(samples),
                changes[mode],
            )
        return DocumentComparison(
            index.collection,
            str(metadata["corpus_fingerprint"]),
            index.embeddings.spec.fingerprint,
            int(metadata["point_count"]),
            config,
            seed,
            repeats,
            len(cases),
            relevance_file_sha256,
            summaries,
            rankings,
        )
