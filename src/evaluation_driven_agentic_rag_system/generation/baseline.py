"""Single-pass retrieval, optional reranking, generation and citation resolution."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from time import perf_counter
from typing import Protocol

from ..observability.tracing import Telemetry, TraceReference, model_usage, span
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
    telemetry: TraceReference | None = None


class BaselineRAG:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        reranker: Reranker | None = None,
        *,
        telemetry: Telemetry | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker
        self.telemetry = telemetry

    def answer(
        self,
        query: str,
        *,
        config: BaselineConfig = BaselineConfig(),
        filters: DenseFilter | None = None,
    ) -> Answer:
        if self.telemetry is None:
            return self._answer(query, config, filters)
        with self.telemetry.request("baseline") as recorded:
            result = self._answer(query, config, filters)
            metrics = result.trace
            recorded.root.note(
                status=result.status,
                reason=result.reason,
                model=self.generator.model_id,
                prompt_version=metrics.prompt_version,
                retrieval_mode=metrics.retrieval_mode,
                rerank_status=metrics.rerank_status,
                retrieved_chunks=metrics.candidates,
                context_chunks=metrics.context_chunks,
                citation_count=len(result.citations),
                prompt_bytes=metrics.prompt_bytes,
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                model_calls=int(metrics.generation_attempts > 0),
                retrieval_calls=1,
                tool_calls=0,
            )
            if result.status == AnswerStatus.ABSTAINED:
                with span("abstain") as observed:
                    if observed:
                        observed.note(reason=result.reason)
            return replace(result, telemetry=recorded.reference)

    def _answer(
        self, query: str, config: BaselineConfig, filters: DenseFilter | None
    ) -> Answer:
        with span("validate_input", kind="guardrail"):
            query = query.strip()
            if not query:
                raise ValueError("Query must not be empty")
            # Validate the fixed envelope before retrieval or inference.
            empty_prompt = build_prompt(
                query, (), max_bytes=config.max_prompt_bytes, max_chunks=1
            )
        before = perf_counter()
        with span("retrieve", kind="retriever") as observed:
            hits = self.retriever.search(
                query, mode=config.mode, config=config.retrieval, filters=filters
            )
            if observed:
                observed.note(retrieved_chunks=len(hits), retrieval_mode=config.mode)
        retrieval_ms = (perf_counter() - before) * 1000
        with span("rerank") as observed:
            ranked = rerank_candidates(query, hits, self.reranker)
            if observed:
                observed.note(
                    rerank_status=ranked.status,
                    model=ranked.model_id,
                    fallback="reranker_unavailable"
                    if ranked.status == RerankStatus.FALLBACK
                    else None,
                    reranked_chunks=len(ranked.evidence)
                    if ranked.status == RerankStatus.APPLIED
                    else None,
                )
        with span("build_context") as observed:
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
            if observed:
                observed.note(
                    context_chunks=len(prompt.evidence), prompt_bytes=prompt.byte_count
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
        with span("model_call", kind="generation") as observed:
            if observed:
                observed.note(
                    model=self.generator.model_id,
                    prompt_version=prompt.version,
                    prompt_bytes=prompt.byte_count,
                    output_token_limit=config.generation.max_output_tokens,
                )
            try:
                generated = self.generator.generate(prompt, config.generation)
            except GenerationError as exc:
                model_usage(
                    observed,
                    model=self.generator.model_id,
                    input_tokens=None,
                    output_tokens=None,
                    attempts=exc.attempts,
                    success=False,
                )
                if observed:
                    observed.note(status="error", reason=AnswerReason.GENERATION_FAILED)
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
            model_usage(
                observed,
                model=self.generator.model_id,
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
                attempts=generated.attempts,
                success=True,
            )
        telemetry = trace(
            generated.model,
            (perf_counter() - before) * 1000,
            generated.attempts,
            generated.input_tokens,
            generated.output_tokens,
        )
        try:
            with span("verify_citations", kind="guardrail"):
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
