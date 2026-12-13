from pathlib import Path

import pytest

pytest.importorskip(
    "qdrant_client", reason="install the dense extra for retrieval tests"
)

from evaluation_driven_agentic_rag_system.ingestion.models import Chunk
from evaluation_driven_agentic_rag_system.retrieval.comparison import (
    document_metrics,
    load_relevance_cases,
)
from evaluation_driven_agentic_rag_system.retrieval.dense import (
    DenseHit,
    rank_scored_points,
)
from evaluation_driven_agentic_rag_system.retrieval.hybrid import (
    RetrievalConfig,
    RetrievalMode,
    assemble_hits,
)
from evaluation_driven_agentic_rag_system.retrieval.lexical import Bm25Config


def _hit(chunk_id: str, doc: str, score: float) -> DenseHit:
    return DenseHit(
        Chunk(
            chunk_id,
            doc,
            doc,
            "sample.md",
            "1",
            "Sample",
            "example",
            0,
            7,
            None,
            None,
            False,
        ),
        score,
        None,
    )


def test_hybrid_deduplicates_chunks_and_keeps_native_score_provenance():
    a, b, c = _hit("a", "doc-a", 1000), _hit("b", "doc-b", 2), _hit("c", "doc-c", 0.3)
    hits = assemble_hits(
        [a, b, b], [c, b], RetrievalMode.HYBRID, RetrievalConfig(limit=3)
    )
    assert [result.chunk.chunk_id for result in hits] == ["b", "a", "c"]
    assert hits[0].score == pytest.approx(2 / 62)
    assert hits[0].bm25.score == 2
    assert hits[0].dense.rank == 2
    assert hits[2].bm25 is None


def test_document_grouping_fuses_best_chunk_from_each_arm():
    b = _hit("b", "shared", 10)
    a = _hit("a", "shared", 0.9)
    x = _hit("x", "other", 1)
    config = RetrievalConfig(limit=2, group_by_document=True)
    hits = assemble_hits([b, b, x], [a], RetrievalMode.HYBRID, config)
    assert [result.chunk.document_id for result in hits] == ["shared", "other"]
    assert hits[0].chunk.chunk_id == "a"
    assert hits[0].bm25.chunk_id == "b"
    assert hits[0].dense.chunk_id == "a"
    assert hits[1].bm25.rank == 2
    assert hits[0].score == pytest.approx(2 / 61)


def test_native_score_ties_are_sorted_by_stable_chunk_id():
    from dataclasses import asdict
    from uuid import UUID

    from qdrant_client import models

    ids = [str(UUID(int=value)) for value in (2, 1)]
    points = [
        models.ScoredPoint(
            id=chunk_id,
            version=0,
            score=1.0,
            payload=asdict(_hit(chunk_id, "shared", 1).chunk),
        )
        for chunk_id in ids
    ]
    assert [hit.chunk.chunk_id for hit in rank_scored_points(points)] == sorted(ids)


def test_empty_branch_and_config_errors():
    a = _hit("a", "one", 0.3)
    hits = assemble_hits([], [a], RetrievalMode.HYBRID, RetrievalConfig())
    assert len(hits) == 1 and hits[0].bm25 is None
    with pytest.raises(ValueError, match="candidate"):
        RetrievalConfig(limit=4, candidate_limit=3)
    with pytest.raises(ValueError, match="weights"):
        RetrievalConfig(bm25_weight=0)
    with pytest.raises(ValueError, match="finite k1"):
        Bm25Config(float("inf"))
    with pytest.raises(ValueError, match="b <= 1"):
        Bm25Config(b=1.01)


def test_document_relevance_rededuplicates_and_scores_at_cutoff():
    scores = document_metrics(
        ["wrong", "wrong", "hit", "outside"],
        frozenset({"hit", "outside"}),
        2,
    )
    assert scores.recall == scores.reciprocal_rank == 0.5
    assert scores.ndcg == pytest.approx(0.3868528)
    assert not scores.all_relevant


def test_development_labels_resolve_to_six_sources():
    root = Path(__file__).parents[1]
    cases = load_relevance_cases(
        root / "corpus/retrieval-development-v1.json", root / "corpus/sources.json"
    )
    assert len(cases) == 15
    assert len(set().union(*(case.relevant_documents for case in cases))) == 6
    assert sum(len(case.relevant_documents) == 2 for case in cases) == 3
