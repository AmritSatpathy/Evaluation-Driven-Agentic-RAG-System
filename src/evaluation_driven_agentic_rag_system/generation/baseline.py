"""Single-pass retrieval, optional reranking, generation and citation resolution."""

from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter
from typing import Protocol

from ..retrieval.dense import DenseFilter
from ..retrieval.hybrid import RetrievalConfig, RetrievalHit, RetrievalMode
from ..retrieval.rerank import Reranker, RerankStatus, rerank_candidates
from .prompt import (
    PROMPT_VERSION,
    Citation,
    InvalidAnswer,
    build_prompt,
    parse_response,
)
from .providers import GenerationConfig, GenerationError, Generator


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        config: RetrievalConfig,
        filters: DenseFilter | None = None,
    ) -> list[RetrievalHit]: ...


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    ERROR = "error"


class AnswerReason(StrEnum):
    NO_EVIDENCE = "no_evidence"
    CONTEXT_EXHAUSTED = "context_exhausted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    GENERATION_FAILED = "generation_failed"
    INVALID_QUERY = "invalid_query"
    AMBIGUOUS_QUERY = "ambiguous_query"
    UNSUPPORTED_QUERY = "unsupported_query"
    TOOLS_REQUIRED = "tools_required"
    TOOL_FAILED = "tool_failed"
    UNSAFE_REQUEST = "unsafe_request"
    UNSAFE_EVIDENCE = "unsafe_evidence"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    VERIFICATION_FAILED = "verification_failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    RETRIEVAL_FAILED = "retrieval_failed"


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    mode: RetrievalMode = RetrievalMode.HYBRID
    retrieval: RetrievalConfig = field(
        default_factory=lambda: RetrievalConfig(limit=12)
    )
    max_context_chunks: int = 4
    max_prompt_bytes: int = 7000
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", RetrievalMode(self.mode))
        if (
            self.max_prompt_bytes < 1
            or not 1 <= self.max_context_chunks <= self.retrieval.limit
        ):
            raise ValueError(
                "Require positive prompt bytes and context chunks within retrieval limit"
            )
        if self.retrieval.group_by_document:
            raise ValueError("Baseline context requires passage-ranked retrieval")


@dataclass(frozen=True, slots=True)
class AnswerTrace:
    model: str
    retrieval_mode: RetrievalMode
    candidates: int
    context_chunks: int
    prompt_bytes: int
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    rerank_status: RerankStatus
    reranker_model: str | None
    rerank_failure: str | None
    input_tokens: int | None
    output_tokens: int | None
    generation_attempts: int
    prompt_version: str = PROMPT_VERSION


@dataclass(frozen=True, slots=True)
class Answer:
    status: AnswerStatus
    answer: str | None
    citations: tuple[Citation, ...]
    reason: AnswerReason | None
    trace: AnswerTrace


class BaselineRAG:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        reranker: Reranker | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker

    def answer(
        self,
        query: str,
        *,
        config: BaselineConfig = BaselineConfig(),
        filters: DenseFilter | None = None,
    ) -> Answer:
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty")
        # Validate the fixed envelope before retrieval or inference.
        empty_prompt = build_prompt(
            query, (), max_bytes=config.max_prompt_bytes, max_chunks=1
        )
        before = perf_counter()
        hits = self.retriever.search(
            query, mode=config.mode, config=config.retrieval, filters=filters
        )
        retrieval_ms = (perf_counter() - before) * 1000
        ranked = rerank_candidates(query, hits, self.reranker)
        prompt = (
            build_prompt(
                query,
                ranked.evidence,
                max_bytes=config.max_prompt_bytes,
                max_chunks=config.max_context_chunks,
            )
            if hits
            else empty_prompt
        )

        def trace(
            model: str,
            elapsed: float = 0,
            attempts: int = 0,
            input_tokens: int | None = None,
            output_tokens: int | None = None,
        ) -> AnswerTrace:
            return AnswerTrace(
                model,
                config.mode,
                len(hits),
                len(prompt.evidence),
                prompt.byte_count,
                retrieval_ms,
                ranked.latency_ms,
                elapsed,
                ranked.status,
                ranked.model_id,
                ranked.failure,
                input_tokens,
                output_tokens,
                attempts,
            )

        if not prompt.evidence:
            reason = (
                AnswerReason.CONTEXT_EXHAUSTED if hits else AnswerReason.NO_EVIDENCE
            )
            return Answer(
                AnswerStatus.ABSTAINED, None, (), reason, trace(self.generator.model_id)
            )
        before = perf_counter()
        try:
            generated = self.generator.generate(prompt, config.generation)
        except GenerationError as exc:
            return Answer(
                AnswerStatus.ERROR,
                None,
                (),
                AnswerReason.GENERATION_FAILED,
                trace(
                    self.generator.model_id,
                    (perf_counter() - before) * 1000,
                    exc.attempts,
                ),
            )
        telemetry = trace(
            generated.model,
            (perf_counter() - before) * 1000,
            generated.attempts,
            generated.input_tokens,
            generated.output_tokens,
        )
        try:
            if generated.finish_reason not in (None, "stop"):
                raise InvalidAnswer("Generation did not finish normally")
            parsed = parse_response(generated.text, prompt)
        except InvalidAnswer:
            return Answer(
                AnswerStatus.ABSTAINED,
                None,
                (),
                AnswerReason.INVALID_MODEL_OUTPUT,
                telemetry,
            )
        if parsed is None:
            return Answer(
                AnswerStatus.ABSTAINED,
                None,
                (),
                AnswerReason.INSUFFICIENT_EVIDENCE,
                telemetry,
            )
        return Answer(
            AnswerStatus.ANSWERED, parsed.answer, parsed.citations, None, telemetry
        )
