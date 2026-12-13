"""Paired exact/HNSW measurements over one frozen dense index."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean, median
from time import perf_counter

from .dense import IndexNotReady, QdrantDenseIndex


@dataclass(frozen=True, slots=True)
class SearchTimings:
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float

    @classmethod
    def summarize(cls, samples: list[float]) -> "SearchTimings":
        ranked = sorted(samples)
        return cls(
            fmean(ranked),
            median(ranked),
            ranked[math.ceil(0.95 * len(ranked)) - 1],
            ranked[math.ceil(0.99 * len(ranked)) - 1],
        )


@dataclass(frozen=True, slots=True)
class DenseComparison:
    collection: str
    corpus_fingerprint: str
    point_count: int
    indexed_vector_count: int
    embedding_profile: str
    query_count: int
    repeats: int
    seed: int
    limit: int
    hnsw_ef: int
    mean_recall_vs_exact: float
    top_one_agreement: float
    exact: SearchTimings
    hnsw: SearchTimings


def compare_exact_hnsw(
    index: QdrantDenseIndex,
    queries: Sequence[str],
    *,
    limit: int = 10,
    hnsw_ef: int = 64,
    repeats: int = 3,
    seed: int = 42,
) -> DenseComparison:
    if not queries or any(not query.strip() for query in queries):
        raise ValueError("Benchmark requires nonempty queries")
    if repeats < 1 or not 1 <= limit <= hnsw_ef:
        raise ValueError("Benchmark requires repeats >= 1 and 1 <= limit <= hnsw_ef")

    def run(vector: list[float], exact: bool) -> tuple[list[str], float]:
        start = perf_counter()
        hits = index._query(
            vector, limit=limit, filters=None, exact=exact, hnsw_ef=hnsw_ef
        )
        elapsed = (perf_counter() - start) * 1000
        return [hit.chunk.chunk_id for hit in hits], elapsed

    with index.ready_collection() as info:
        metadata = info.config.metadata or {}
        point_count = int(metadata["point_count"])
        indexed = info.indexed_vectors_count or 0
        threshold_bytes = info.config.hnsw_config.full_scan_threshold * 1024
        vector_bytes = index.embeddings.spec.dimension * 4
        if (
            point_count == 0
            or indexed < point_count
            or point_count * vector_bytes < threshold_bytes
        ):
            raise IndexNotReady(
                "The benchmark requires a fully HNSW-indexed, nonempty collection"
            )

        vectors = [index.embeddings.embed_query(query) for query in queries]
        for vector in vectors:
            run(vector, exact=True)
            run(vector, exact=False)

        rng = Random(seed)
        timings: dict[bool, list[float]] = {True: [], False: []}
        recalls = []
        agreements = []
        for _ in range(repeats):
            for i in rng.sample(range(len(vectors)), len(vectors)):
                hits = {}
                for exact in rng.sample((True, False), 2):
                    hits[exact], elapsed = run(vectors[i], exact)
                    timings[exact].append(elapsed)
                if not hits[True] or not hits[False]:
                    raise IndexNotReady(
                        "A paired search returned no hits on a nonempty collection"
                    )
                recalls.append(
                    len(set(hits[False]).intersection(hits[True])) / len(hits[True])
                )
                agreements.append(hits[False][0] == hits[True][0])

        return DenseComparison(
            index.collection,
            str(metadata["corpus_fingerprint"]),
            point_count,
            indexed,
            index.embeddings.spec.fingerprint,
            len(queries),
            repeats,
            seed,
            limit,
            hnsw_ef,
            fmean(recalls),
            fmean(agreements),
            SearchTimings.summarize(timings[True]),
            SearchTimings.summarize(timings[False]),
        )
