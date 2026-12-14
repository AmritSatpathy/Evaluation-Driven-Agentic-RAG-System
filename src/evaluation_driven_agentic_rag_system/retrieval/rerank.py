"""CPU cross-encoder scoring with stable first-stage fallback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from .embeddings import model_files_digest

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    from .hybrid import RetrievalHit

DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"


class RerankerUnavailable(RuntimeError):
    """The requested cross-encoder could not produce usable scores."""


class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]: ...


class FastEmbedReranker:
    def __init__(
        self, directory: Path, *, batch_size: int = 8, threads: int = 2
    ) -> None:
        if batch_size < 1 or threads < 1:
            raise ValueError("Reranker batch size and threads must be positive")
        self._directory = directory
        self._batch_size = batch_size
        self._threads = threads
        self._encoder: TextCrossEncoder | None = None
        self._artifact: str | None = None

    @property
    def model_id(self) -> str:
        return f"{DEFAULT_RERANKER}@{DEFAULT_RERANKER_REVISION}"

    @property
    def fingerprint(self) -> str | None:
        if self._artifact is None:
            return None
        return f"{self._artifact} fastembed/{version('fastembed')} onnxruntime/{version('onnxruntime')}"

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        try:
            if self._encoder is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._artifact = model_files_digest(self._directory)
                self._encoder = TextCrossEncoder(
                    DEFAULT_RERANKER,
                    threads=self._threads,
                    providers=["CPUExecutionProvider"],
                    specific_model_path=str(self._directory.resolve()),
                    local_files_only=True,
                )
            return tuple(
                float(score)
                for score in self._encoder.rerank(
                    query,
                    passages,
                    batch_size=self._batch_size,
                )
            )
        except Exception as exc:  # Third-party initialization and inference errors use the baseline ranking.
            self._encoder = None
            raise RerankerUnavailable(type(exc).__name__) from exc


class RerankStatus(StrEnum):
    DISABLED = "disabled"
    APPLIED = "applied"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class ScoredEvidence:
    hit: RetrievalHit
    retrieval_rank: int
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RerankResult:
    evidence: tuple[ScoredEvidence, ...]
    status: RerankStatus
    latency_ms: float
    model_id: str | None = None
    failure: str | None = None


def rerank_candidates(
    query: str,
    hits: Sequence[RetrievalHit],
    reranker: Reranker | None,
) -> RerankResult:
    original = tuple(
        ScoredEvidence(hit, rank) for rank, hit in enumerate(hits, start=1)
    )
    if reranker is None or not original:
        return RerankResult(original, RerankStatus.DISABLED, 0.0)
    before = perf_counter()
    try:
        scores = tuple(
            reranker.score(query, [entry.hit.chunk.text for entry in original])
        )
        if len(scores) != len(original) or not all(isfinite(value) for value in scores):
            raise RerankerUnavailable("invalid_scores")
    except RerankerUnavailable as exc:
        return RerankResult(
            original,
            RerankStatus.FALLBACK,
            (perf_counter() - before) * 1000,
            reranker.model_id,
            str(exc),
        )
    ranked = tuple(
        ScoredEvidence(entry.hit, entry.retrieval_rank, score)
        for entry, score in sorted(
            zip(original, scores, strict=True), key=lambda pair: -pair[1]
        )
    )
    return RerankResult(
        ranked,
        RerankStatus.APPLIED,
        (perf_counter() - before) * 1000,
        reranker.model_id,
    )
