"""Explicit, bounded LangGraph control flow for the technical QA baseline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from time import monotonic
from typing import TypedDict, TypeVar

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ..generation.baseline import (
    Answer,
    AnswerReason,
    AnswerStatus,
    AnswerTrace,
    BaselineConfig,
    Retriever,
)
from ..generation.grounding import (
    DRAFT_SCHEMA,
    DRAFT_SCHEMA_NAME,
    DRAFT_SYSTEM,
    GROUNDING_VERSION,
    JUDGE_PROMPT_RESERVE,
    JUDGE_SCHEMA,
    JUDGE_SCHEMA_NAME,
    RELEVANCE_MIN,
    SUPPORT_MIN,
    Claim,
    ClaimCheck,
    Verdict,
    build_judge_prompt,
    check_claims,
    parse_claims,
    parse_judgement,
    relevance_score,
    render_claims,
)
from ..generation.guardrails import GuardViolation, screen_text
from ..generation.prompt import (
    ANSWER_SCHEMA,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    InvalidAnswer,
    ParsedAnswer,
    Prompt,
    build_prompt,
    parse_response,
)
from ..generation.providers import (
    GenerationError,
    GenerationResult,
    StructuredGenerator,
)
from ..observability.tracing import (
    Telemetry,
    TraceReference,
    model_usage,
    span,
    tracing_active,
)
from ..retrieval.dense import DenseFilter, IndexNotReady
from ..retrieval.hybrid import RetrievalHit
from ..retrieval.rerank import Reranker, RerankResult, RerankStatus, rerank_candidates
from ..tools.policy import (
    ToolCall,
    ToolExecutor,
    ToolResult,
    ToolStatus,
    parse_tool_call,
)
from .adaptive import (
    Bridge,
    Coverage,
    Passage,
    PlanKind,
    QueryPlan,
    RetrievedBatch,
    SearchPurpose,
    SearchQuery,
    discover_bridge,
    evidence_coverage,
    first_search,
    hit_passage,
    merge_batches,
    next_search,
    plan_query,
    prompt_passage,
)
from .budget import (
    CHAT_FRAMING_RESERVE,
    BudgetExceeded,
    BudgetLimit,
    BudgetUsage,
    RunBudget,
    Stage,
    WorkflowLimits,
)
from .routing import (
    QueryClass,
    Route,
    RoutingDecision,
    RoutingMode,
    classify,
    parse_route,
    preliminary_route,
    route_prompt,
    route_schema,
)

T = TypeVar("T")
_ADAPTIVE_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + " The question has two parts. Answer both parts and include the "
    "supporting evidence ID for each part in citation_ids."
)
_ADAPTIVE_PROMPT_VERSION = "adaptive-multipart-v1"
_TERMINAL_ROUTES = {
    Route.CLARIFY: AnswerReason.AMBIGUOUS_QUERY,
    Route.ABSTAIN: AnswerReason.UNSUPPORTED_QUERY,
    Route.TOOLS_REQUIRED: AnswerReason.TOOLS_REQUIRED,
}
_ERROR_REASONS = frozenset(
    {AnswerReason.GENERATION_FAILED, AnswerReason.RETRIEVAL_FAILED}
)


class WorkflowState(TypedDict, total=False):
    query: str
    normalized_query: str
    query_class: QueryClass
    decision: RoutingDecision
    active_route: Route
    retrieval_routes: tuple[Route, ...]
    hits: list[RetrievalHit]
    reranked: RerankResult
    retry_retrieval: bool
    evidence_sufficient: bool
    prompt: Prompt
    generated: GenerationResult
    parsed: ParsedAnswer
    generation_attempts: int
    reason: AnswerReason
    budget_limit: BudgetLimit
    error: str
    completed: bool
    plan: QueryPlan
    search_query: SearchQuery
    batches: tuple[RetrievedBatch, ...]
    bridge: Bridge
    coverage: Coverage
    searches: tuple[SearchQuery, ...]
    adaptive_enabled: bool
    tool_call: ToolCall
    tool_result: ToolResult
    guarded: bool
    filtered_chunks: int
    guard_violation: GuardViolation
    relevance: float
    grounding_clauses: tuple[str, ...]
    claims: tuple[Claim, ...]
    claim_checks: tuple[ClaimCheck, ...]
    judge_complete: bool


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    routing: RoutingMode = RoutingMode.DETERMINISTIC
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    limits: WorkflowLimits = field(default_factory=WorkflowLimits)
    max_query_bytes: int = 2048
    adaptive_retrieval: bool = False
    verify_evidence: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "routing", RoutingMode(self.routing))
        if self.max_query_bytes < 1:
            raise ValueError("Query byte limit must be positive")


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    answer: Answer
    decision: RoutingDecision | None
    retrieval_routes: tuple[Route, ...]
    stages: tuple[Stage, ...]
    limits: WorkflowLimits
    usage: BudgetUsage
    budget_limit: BudgetLimit | None
    error: str | None
    evidence_sufficient: bool | None
    adaptive: AdaptiveTrace | None = None
    context: tuple[ContextSpan, ...] = ()
    tool: ToolResult | None = None
    grounding: GroundingTrace | None = None
    telemetry: TraceReference | None = None


@dataclass(frozen=True, slots=True)
class ContextSpan:
    chunk_id: str
    document_id: str
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class AdaptiveTrace:
    plan: QueryPlan
    searches: tuple[SearchQuery, ...]
    bridge: Bridge | None
    coverage: Coverage | None


@dataclass(frozen=True, slots=True)
class GroundingTrace:
    policy: str
    filtered_chunks: int
    relevance: float | None
    claims: tuple[ClaimCheck, ...]
    judge_complete: bool | None
    violation: GuardViolation | None


@dataclass(slots=True)
class _RunContext:
    config: WorkflowConfig
    budget: RunBudget
    filters: DenseFilter | None


_Node = Callable[[WorkflowState, _RunContext], WorkflowState]


class AgenticRAG:
    """A reusable graph with per-run state and a bounded worker for synchronous adapters."""

    def __init__(
        self,
        retriever: Retriever,
        generator: StructuredGenerator,
        reranker: Reranker | None = None,
        *,
        tools: ToolExecutor | None = None,
        telemetry: Telemetry | None = None,
        workers: int = 1,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker
        self.tools = tools
        self.telemetry = telemetry
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="rag-graph"
        )
        self._graph = self._compile()

    def close(self, *, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _compile(self):
        graph = StateGraph(WorkflowState, context_schema=_RunContext)
        nodes = (
            ("validate_input", self._validate_input, "classify_query"),
            ("classify_query", self._classify_query, "select_route"),
            ("select_route", self._select_route, "retrieve"),
            ("execute_tool", self._execute_tool, "validate_output"),
            ("plan_queries", self._plan_queries, "retrieve"),
            ("retrieve", self._retrieve, "rerank"),
            ("rerank", self._rerank, "assess_evidence"),
            ("assess_evidence", self._assess_evidence, "build_context"),
            ("build_context", self._build_context, "generate"),
            ("generate", self._generate, "verify_citations"),
            ("verify_citations", self._verify_citations, "validate_output"),
            ("verify_claims", self._verify_claims, "validate_output"),
            ("validate_output", self._validate_output, END),
            ("abstain", self._abstain, END),
        )
        for name, node, _ in nodes:
            graph.add_node(name, self._bounded(name, node))
        graph.add_edge(START, "validate_input")
        for name, _, successor in nodes:
            if name == "abstain":
                graph.add_edge(name, END)
            elif name == "assess_evidence":
                graph.add_conditional_edges(
                    name,
                    self._after_evidence,
                    ["abstain", "retrieve", "rerank", "build_context"],
                )
            elif name == "select_route":
                graph.add_conditional_edges(
                    name,
                    self._after_route,
                    ["abstain", "retrieve", "plan_queries", "execute_tool"],
                )
            elif name == "verify_citations":
                graph.add_conditional_edges(
                    name,
                    self._after_citations,
                    ["abstain", "verify_claims", "validate_output"],
                )
            elif name in {"retrieve", "rerank"}:
                adaptive_next = {
                    "retrieve": "assess_evidence",
                    "rerank": "build_context",
                }[name]
                graph.add_conditional_edges(
                    name,
                    partial(
                        self._after_stage,
                        successor=successor,
                        adaptive_next=adaptive_next,
                    ),
                    ["abstain", successor, adaptive_next],
                )
            else:
                graph.add_conditional_edges(
                    name,
                    partial(self._next_step, successor=successor),
                    ["abstain", successor],
                )
        return graph.compile()

    @staticmethod
    def _next_step(state: WorkflowState, *, successor: str) -> str:
        return (
            "abstain" if "reason" in state and not state.get("completed") else successor
        )

    @staticmethod
    def _after_evidence(state: WorkflowState) -> str:
        if "reason" in state:
            return "abstain"
        if state.get("retry_retrieval"):
            return "retrieve"
        return "rerank" if "plan" in state else "build_context"

    @classmethod
    def _after_route(cls, state: WorkflowState) -> str:
        if "tool_call" in state and "reason" not in state:
            return "execute_tool"
        return cls._after_stage(
            state, successor="retrieve", adaptive_next="plan_queries"
        )

    @staticmethod
    def _after_citations(state: WorkflowState) -> str:
        if "reason" in state:
            return "abstain"
        return "verify_claims" if state.get("guarded") else "validate_output"

    @staticmethod
    def _after_stage(
        state: WorkflowState, *, successor: str, adaptive_next: str
    ) -> str:
        if "reason" in state:
            return "abstain"
        return adaptive_next if state.get("adaptive_enabled") else successor

    @staticmethod
    def _bounded(name: str, node: _Node):
        kind = {
            "retrieve": "retriever",
            "execute_tool": "tool",
            "validate_input": "guardrail",
            "verify_citations": "guardrail",
            "verify_claims": "evaluator",
            "validate_output": "guardrail",
        }.get(name, "span")

        def invoke(
            state: WorkflowState, runtime: Runtime[_RunContext]
        ) -> WorkflowState:
            run = runtime.context
            budget = run.budget
            started = monotonic()
            entered = False
            with span(name, kind=kind) as observed:
                try:
                    if name != "abstain":
                        budget.check_step(terminal=name == "validate_output")
                    entered = True
                    update = node(state, run)
                except BudgetExceeded as exc:
                    update = {
                        "reason": AnswerReason.BUDGET_EXHAUSTED,
                        "budget_limit": exc.limit,
                    }
                if entered:
                    budget.stages.append(Stage(name, (monotonic() - started) * 1000))
                if observed:
                    decision = update.get("decision")
                    ranked = update.get("reranked")
                    tool = update.get("tool_result")
                    route = state.get("active_route")
                    observed.note(
                        reason=update.get("reason")
                        or (state.get("reason") if name == "abstain" else None),
                        budget_limit=update.get("budget_limit"),
                        status="error"
                        if update.get("reason") in _ERROR_REASONS
                        else None,
                        evidence_sufficient=update.get("evidence_sufficient"),
                        route=decision.route if decision else None,
                        fallback="router_fallback"
                        if decision and decision.fallback_reason
                        else "reranker_unavailable"
                        if ranked and ranked.status == RerankStatus.FALLBACK
                        else None,
                        used_fallback=True if update.get("retry_retrieval") else None,
                        retrieval_mode=route.retrieval_mode
                        if name == "retrieve" and route
                        else None,
                        retrieved_chunks=len(update["hits"])
                        if "hits" in update
                        else None,
                        filtered_chunks=update.get("filtered_chunks"),
                        rerank_status=ranked.status if ranked else None,
                        model=ranked.model_id if ranked else None,
                        reranked_chunks=len(ranked.evidence)
                        if ranked and ranked.status == RerankStatus.APPLIED
                        else None,
                        tool_name=tool.tool if tool else None,
                        tool_status=tool.status if tool else None,
                        tool_output_bytes=tool.output_bytes if tool else None,
                    )
            return update

        return invoke

    def _call(self, run: _RunContext, operation: Callable[[], T]) -> T:
        run.budget.check_time()
        if tracing_active():
            pending = self._executor.submit(copy_context().run, operation)
        else:
            pending = self._executor.submit(operation)
        try:
            return pending.result(timeout=run.budget.remaining_seconds())
        except TimeoutError as exc:
            if pending.done() and pending.exception() is exc:
                raise
            pending.cancel()
            raise BudgetExceeded(BudgetLimit.DURATION) from exc

    def _model_call(
        self,
        run: _RunContext,
        prompt: Prompt,
        wanted_tokens: int,
        *,
        schema: dict,
        schema_name: str,
    ) -> GenerationResult:
        budget = run.budget
        budget.check_time()
        output_cap = budget.reserve_model(prompt.byte_count, wanted_tokens)
        config = replace(run.config.baseline.generation, max_output_tokens=output_cap)
        with span("model_call", kind="generation") as observed:
            if observed:
                observed.note(
                    model=self.generator.model_id,
                    prompt_version=prompt.version,
                    schema=schema_name,
                    prompt_bytes=prompt.byte_count,
                    output_token_limit=output_cap,
                )
            try:
                generated = self._call(
                    run,
                    partial(
                        self.generator.generate_structured,
                        prompt,
                        config,
                        schema=schema,
                        schema_name=schema_name,
                        deadline_timeout=budget.remaining_seconds(),
                    ),
                )
            except (GenerationError, BudgetExceeded) as exc:
                budget.record_missing_response()
                model_usage(
                    observed,
                    model=self.generator.model_id,
                    input_tokens=None,
                    output_tokens=None,
                    attempts=exc.attempts if isinstance(exc, GenerationError) else 1,
                    success=False,
                )
                raise
            model_usage(
                observed,
                model=self.generator.model_id,
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
                attempts=generated.attempts,
                success=True,
            )
            budget.record(generated, prompt.byte_count, output_cap)
        return generated

    @staticmethod
    def _validate_input(state: WorkflowState, run: _RunContext) -> WorkflowState:
        query = state["query"]
        if not isinstance(query, str):
            return {"reason": AnswerReason.INVALID_QUERY, "error": "query_type"}
        if len(query) > run.config.max_query_bytes:
            return {
                "reason": AnswerReason.INVALID_QUERY,
                "error": "query_size_or_content",
            }
        try:
            encoded = query.encode()
        except UnicodeError:
            return {"reason": AnswerReason.INVALID_QUERY, "error": "query_encoding"}
        query = query.strip()
        if not query or b"\x00" in encoded or len(encoded) > run.config.max_query_bytes:
            return {
                "reason": AnswerReason.INVALID_QUERY,
                "error": "query_size_or_content",
            }
        if run.config.verify_evidence and (
            violation := screen_text(query, request=True)
        ):
            return {"reason": AnswerReason.UNSAFE_REQUEST, "guard_violation": violation}
        return {"normalized_query": query, "guarded": run.config.verify_evidence}

    def _classify_query(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        query = state["normalized_query"]
        if self.tools is not None and (call := parse_tool_call(query)) is not None:
            return {"query_class": QueryClass.TOOLS_REQUIRED, "tool_call": call}
        return {"query_class": classify(query)}

    def _select_route(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        config = run.config
        decision = preliminary_route(
            state["query_class"],
            config.routing,
            config.baseline.mode,
            reranker_available=self.reranker is not None,
        )
        if "tool_call" in state:
            return {"decision": decision}
        if config.routing == RoutingMode.MODEL and decision.source != "policy":
            decision = self._model_route(state["normalized_query"], run, decision)
        if decision.route in _TERMINAL_ROUTES:
            return {"decision": decision, "reason": _TERMINAL_ROUTES[decision.route]}
        if config.adaptive_retrieval and config.routing != RoutingMode.FIXED:
            return {
                "decision": decision,
                "active_route": decision.route,
                "adaptive_enabled": True,
            }
        return {"decision": decision, "active_route": decision.route}

    def _execute_tool(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        tools = self.tools
        assert tools is not None
        run.budget.consume_tool()
        result = self._call(
            run,
            lambda: tools.execute(
                state["tool_call"], timeout_seconds=run.budget.remaining_seconds()
            ),
        )
        run.budget.check_time()
        if (
            run.config.verify_evidence
            and result.answer
            and screen_text(result.answer, request=True)
        ):
            result = ToolResult(
                result.tool, ToolStatus.INVALID_OUTPUT, result.elapsed_ms
            )
        if result.status != ToolStatus.OK:
            return {"tool_result": result, "reason": AnswerReason.TOOL_FAILED}
        return {"tool_result": result}

    @staticmethod
    def _plan_queries(state: WorkflowState, run: _RunContext) -> WorkflowState:
        plan = plan_query(state["normalized_query"])
        return {"plan": plan, "search_query": first_search(plan)}

    def _model_route(
        self, query: str, run: _RunContext, fallback: RoutingDecision
    ) -> RoutingDecision:
        reranker_available = self.reranker is not None
        wanted = min(48, run.config.baseline.generation.max_output_tokens)
        try:
            generated = self._model_call(
                run,
                route_prompt(query),
                wanted,
                schema=route_schema(reranker_available=reranker_available),
                schema_name="retrieval_route",
            )
            if generated.finish_reason not in (None, "stop"):
                raise ValueError("truncated_route")
            route = parse_route(generated.text, reranker_available=reranker_available)
        except GenerationError:
            return replace(fallback, fallback_reason="router_unavailable")
        except ValueError as exc:
            return replace(fallback, fallback_reason=str(exc))
        return replace(fallback, route=route, source="model")

    def _retrieve(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        run.budget.consume_retrieval()
        route = state["active_route"]
        mode = route.retrieval_mode
        assert mode is not None
        routes = (*state.get("retrieval_routes", ()), route)
        search = state.get("search_query")
        update: WorkflowState = {"retrieval_routes": routes}
        if search is not None:
            update["searches"] = (*state.get("searches", ()), search)
        try:
            hits = self._call(
                run,
                partial(
                    self.retriever.search,
                    search.text if search else state["normalized_query"],
                    mode=mode,
                    config=run.config.baseline.retrieval,
                    filters=run.filters,
                ),
            )
        except (
            IndexNotReady,
            UnexpectedResponse,
            ResponseHandlingException,
            OSError,
        ) as exc:
            return {
                **update,
                "reason": AnswerReason.RETRIEVAL_FAILED,
                "error": type(exc).__name__,
            }
        except BudgetExceeded as exc:
            return {
                **update,
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": exc.limit,
            }
        if state.get("guarded"):
            with span("screen_evidence", kind="guardrail"):
                safe_hits = [
                    hit
                    for hit in hits
                    if screen_text(
                        "\n".join(
                            (
                                hit.chunk.title,
                                hit.chunk.heading or "",
                                hit.chunk.version,
                                hit.chunk.source,
                                hit.chunk.text,
                            )
                        ),
                        request=True,
                    )
                    is None
                ]
            discarded = len(hits) - len(safe_hits)
            update["filtered_chunks"] = state.get("filtered_chunks", 0) + discarded
            hits = safe_hits
            if discarded and not hits and not state.get("batches"):
                return {
                    **update,
                    "evidence_sufficient": False,
                    "reason": AnswerReason.UNSAFE_EVIDENCE,
                }
        if search is not None:
            batches = (*state.get("batches", ()), RetrievedBatch(search, tuple(hits)))
            update["batches"] = batches
            with span("merge_query_results"):
                hits = merge_batches(batches, k=run.config.baseline.retrieval.rrf_k)
        update["hits"] = hits
        return update

    def _rerank(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        enabled = (
            state["active_route"] == Route.HYBRID_RERANK
            or run.config.routing == RoutingMode.FIXED
        )
        reranker = self.reranker if enabled else None
        query, hits = state["normalized_query"], state["hits"]
        if "coverage" in state:
            required = set(state["coverage"].chunk_ids)
            hits = sorted(hits, key=lambda hit: hit.chunk.chunk_id not in required)[
                : run.config.baseline.retrieval.limit
            ]
        ranked = (
            self._call(run, partial(rerank_candidates, query, hits, reranker))
            if reranker is not None and hits
            else rerank_candidates(query, hits, None)
        )
        return {"reranked": ranked}

    @staticmethod
    def _assess_evidence(state: WorkflowState, run: _RunContext) -> WorkflowState:
        if "plan" in state:
            return AgenticRAG._assess_adaptive(state, run)
        if state["reranked"].evidence:
            return {"evidence_sufficient": True, "retry_retrieval": False}
        if (
            state["active_route"] not in (Route.BM25, Route.DENSE)
            or run.config.routing == RoutingMode.FIXED
        ):
            return {"evidence_sufficient": False, "reason": AnswerReason.NO_EVIDENCE}
        if run.budget.retrieval_calls >= run.config.limits.max_retrieval_calls:
            return {
                "evidence_sufficient": False,
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": BudgetLimit.RETRIEVAL_CALLS,
            }
        return {
            "evidence_sufficient": False,
            "active_route": Route.HYBRID,
            "retry_retrieval": True,
        }

    @staticmethod
    def _assess_adaptive(state: WorkflowState, run: _RunContext) -> WorkflowState:
        plan, batches = state["plan"], state["batches"]
        bridge = state.get("bridge")
        if plan.kind == PlanKind.BRIDGE and bridge is None:
            bridge = discover_bridge(plan.clauses[0], state["hits"])
        coverage = AgenticRAG._coverage(
            state, [hit_passage(hit) for hit in state["hits"]], bridge
        )
        update: WorkflowState = {
            "coverage": coverage,
            "evidence_sufficient": coverage.complete,
        }
        if bridge is not None:
            update["bridge"] = bridge
        if coverage.complete:
            return {**update, "retry_retrieval": False}
        search = next_search(
            plan,
            batches,
            coverage,
            bridge=bridge,
            max_bytes=run.config.max_query_bytes,
        )
        if (
            search is None
            and len(batches) == 1
            and state["active_route"] in {Route.BM25, Route.DENSE}
            and (plan.kind != PlanKind.BRIDGE or bridge is None)
        ):
            search = SearchQuery(batches[0].query.text, SearchPurpose.HYBRID_RETRY)
        if search is None:
            reason = (
                AnswerReason.INSUFFICIENT_EVIDENCE
                if state["hits"]
                else AnswerReason.NO_EVIDENCE
            )
            return {**update, "reason": reason}
        if run.budget.retrieval_calls >= run.config.limits.max_retrieval_calls:
            return {
                **update,
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": BudgetLimit.RETRIEVAL_CALLS,
            }
        followup_route = (
            Route.HYBRID_RERANK
            if state["decision"].route == Route.HYBRID_RERANK
            else Route.HYBRID
        )
        return {
            **update,
            "search_query": search,
            "active_route": followup_route,
            "retry_retrieval": True,
        }

    @staticmethod
    def _coverage(
        state: WorkflowState, passages: Sequence[Passage], bridge: Bridge | None
    ) -> Coverage:
        followup = next(
            (
                batch
                for batch in state["batches"]
                if batch.query.purpose == SearchPurpose.BRIDGE_FOLLOWUP
            ),
            None,
        )
        return evidence_coverage(
            state["plan"],
            passages,
            bridge=bridge,
            followup=followup.query if followup else None,
            followup_chunk_ids=frozenset(hit.chunk.chunk_id for hit in followup.hits)
            if followup
            else frozenset(),
        )

    @staticmethod
    def _build_context(state: WorkflowState, run: _RunContext) -> WorkflowState:
        baseline = run.config.baseline
        token_bytes = run.budget.prompt_bytes_left()
        guarded = state.get("guarded", False)
        if guarded:
            token_bytes = max(
                0, (token_bytes - JUDGE_PROMPT_RESERVE - CHAT_FRAMING_RESERVE) // 2
            )
        max_bytes = min(baseline.max_prompt_bytes, token_bytes)
        ranked = state["reranked"].evidence
        if "coverage" in state:
            required = tuple(dict.fromkeys(state["coverage"].chunk_ids))
            priority = {key: rank for rank, key in enumerate(required)}
            ranked = tuple(
                sorted(
                    ranked,
                    key=lambda entry: priority.get(
                        entry.hit.chunk.chunk_id, len(priority)
                    ),
                )
            )
        try:
            multipart = "plan" in state and state["plan"].kind != PlanKind.SINGLE
            prompt = build_prompt(
                state["normalized_query"],
                ranked,
                max_bytes=max_bytes,
                max_chunks=baseline.max_context_chunks,
                system=DRAFT_SYSTEM
                if guarded
                else (_ADAPTIVE_SYSTEM_PROMPT if multipart else SYSTEM_PROMPT),
                version=GROUNDING_VERSION
                if guarded
                else (_ADAPTIVE_PROMPT_VERSION if multipart else PROMPT_VERSION),
            )
        except ValueError:
            if token_bytes <= baseline.max_prompt_bytes:
                raise BudgetExceeded(BudgetLimit.INPUT_TOKENS) from None
            return {"reason": AnswerReason.CONTEXT_EXHAUSTED}
        if not prompt.evidence:
            if token_bytes <= baseline.max_prompt_bytes:
                raise BudgetExceeded(BudgetLimit.INPUT_TOKENS)
            return {"prompt": prompt, "reason": AnswerReason.CONTEXT_EXHAUSTED}
        update: WorkflowState = {"prompt": prompt}
        if "plan" in state:
            coverage = AgenticRAG._coverage(
                state,
                [prompt_passage(citation) for citation in prompt.evidence],
                state.get("bridge"),
            )
            if not coverage.complete:
                return {
                    "prompt": prompt,
                    "coverage": coverage,
                    "evidence_sufficient": False,
                    "reason": AnswerReason.CONTEXT_EXHAUSTED,
                }
            update["coverage"] = coverage
        if guarded:
            plan = state.get("plan") or plan_query(state["normalized_query"])
            followup = next(
                (
                    query.text
                    for query in state.get("searches", ())
                    if query.purpose == SearchPurpose.BRIDGE_FOLLOWUP
                ),
                None,
            )
            clauses = (*plan.clauses[:-1], followup) if followup else plan.clauses
            scores = [
                max(relevance_score(clause, item.excerpt) for item in prompt.evidence)
                for clause in clauses
            ]
            relevance = min(scores)
            update["grounding_clauses"] = clauses
            update["relevance"] = relevance
            if relevance < RELEVANCE_MIN:
                update["evidence_sufficient"] = False
                update["reason"] = AnswerReason.INSUFFICIENT_EVIDENCE
        return update

    def _generate(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        before = run.budget.model_calls
        guarded = state.get("guarded", False)
        try:
            result = self._model_call(
                run,
                state["prompt"],
                run.config.baseline.generation.max_output_tokens,
                schema=DRAFT_SCHEMA if guarded else ANSWER_SCHEMA,
                schema_name=DRAFT_SCHEMA_NAME if guarded else "baseline_answer",
            )
        except GenerationError as exc:
            return {
                "reason": AnswerReason.GENERATION_FAILED,
                "error": str(exc),
                "generation_attempts": exc.attempts,
            }
        except BudgetExceeded as exc:
            return {
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": exc.limit,
                "generation_attempts": run.budget.model_calls - before,
            }
        return {"generated": result, "generation_attempts": result.attempts}

    @staticmethod
    def _verify_citations(state: WorkflowState, run: _RunContext) -> WorkflowState:
        result = state["generated"]
        guarded = state.get("guarded", False)
        claims: tuple[Claim, ...] = ()
        try:
            if result.finish_reason not in (None, "stop"):
                raise InvalidAnswer("incomplete_generation")
            if guarded:
                claims = parse_claims(result.text, state["prompt"])
                parsed = render_claims(claims) if claims else None
            else:
                parsed = parse_response(result.text, state["prompt"])
        except InvalidAnswer as exc:
            update: WorkflowState = {"reason": AnswerReason.INVALID_MODEL_OUTPUT}
            if guarded:
                update["error"] = str(exc)
            return update
        if parsed is None:
            return {"reason": AnswerReason.INSUFFICIENT_EVIDENCE}
        if (plan := state.get("plan")) is not None and plan.kind != PlanKind.SINGLE:
            cited = AgenticRAG._coverage(
                state,
                [prompt_passage(citation) for citation in parsed.citations],
                state.get("bridge"),
            )
            if not cited.complete:
                return {
                    "reason": AnswerReason.INSUFFICIENT_EVIDENCE,
                    "error": "citations_missing_required_part",
                }
        if guarded and any(
            max(relevance_score(clause, item.excerpt) for item in parsed.citations)
            < RELEVANCE_MIN
            for clause in state["grounding_clauses"]
        ):
            return {
                "reason": AnswerReason.INSUFFICIENT_EVIDENCE,
                "error": "citations_missing_required_part",
            }
        return {"parsed": parsed, "claims": claims} if guarded else {"parsed": parsed}

    def _verify_claims(self, state: WorkflowState, run: _RunContext) -> WorkflowState:
        claims = state["claims"]
        checks = check_claims(claims, state["prompt"].evidence)
        update: WorkflowState = {"claim_checks": checks}
        if any(check.conflicting_ids for check in checks):
            return {**update, "reason": AnswerReason.CONFLICTING_EVIDENCE}
        if any(min(check.support_scores) < SUPPORT_MIN for check in checks):
            return {**update, "reason": AnswerReason.UNSUPPORTED_CLAIM}

        prompt = build_judge_prompt(state["prompt"], claims)
        if prompt.byte_count > run.config.baseline.max_prompt_bytes:
            return {
                **update,
                "reason": AnswerReason.CONTEXT_EXHAUSTED,
                "error": "judge_prompt_limit",
            }
        try:
            result = self._model_call(
                run, prompt, 64, schema=JUDGE_SCHEMA, schema_name=JUDGE_SCHEMA_NAME
            )
            if result.finish_reason not in (None, "stop"):
                raise InvalidAnswer("incomplete_judgement")
            complete, verdicts = parse_judgement(result.text, len(claims))
        except BudgetExceeded as exc:
            return {
                **update,
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": exc.limit,
            }
        except (GenerationError, InvalidAnswer):
            return {**update, "reason": AnswerReason.VERIFICATION_FAILED}

        update["judge_complete"] = complete
        update["claim_checks"] = tuple(
            replace(check, verdict=verdict)
            for check, verdict in zip(checks, verdicts, strict=True)
        )
        if Verdict.CONFLICTING in verdicts:
            update["reason"] = AnswerReason.CONFLICTING_EVIDENCE
        elif Verdict.UNSUPPORTED in verdicts:
            update["reason"] = AnswerReason.UNSUPPORTED_CLAIM
        elif not complete:
            update["reason"] = AnswerReason.INSUFFICIENT_EVIDENCE
        return update

    @staticmethod
    def _validate_output(state: WorkflowState, run: _RunContext) -> WorkflowState:
        if tool := state.get("tool_result"):
            if not tool.answer or tool.data is None:
                return {"reason": AnswerReason.TOOL_FAILED, "completed": True}
            return {"completed": True}
        parsed = state["parsed"]
        if not parsed.answer or not parsed.citations:
            return {"reason": AnswerReason.INVALID_MODEL_OUTPUT, "completed": True}
        return {"completed": True}

    @staticmethod
    def _abstain(state: WorkflowState, run: _RunContext) -> WorkflowState:
        return {"completed": True}

    def invoke(
        self,
        query: str,
        *,
        config: WorkflowConfig = WorkflowConfig(),
        filters: DenseFilter | None = None,
    ) -> WorkflowResult:
        if self.telemetry is None:
            return self._invoke(query, config, filters)
        with self.telemetry.request("agent") as trace:
            result = self._invoke(query, config, filters)
            answer, usage = result.answer, result.usage
            trace.root.note(
                status=answer.status,
                reason=answer.reason,
                model=self.generator.model_id,
                routing=result.decision.mode if result.decision else None,
                route=result.decision.route if result.decision else None,
                fallback="router_fallback"
                if result.decision and result.decision.fallback_reason
                else None,
                prompt_version=answer.trace.prompt_version,
                retrieval_mode=answer.trace.retrieval_mode,
                rerank_status=answer.trace.rerank_status,
                retrieved_chunks=answer.trace.candidates,
                context_chunks=answer.trace.context_chunks,
                prompt_bytes=answer.trace.prompt_bytes,
                citation_count=len(answer.citations),
                input_tokens=usage.reported_input_tokens,
                output_tokens=usage.reported_output_tokens,
                input_tokens_charged=usage.input_tokens_charged,
                output_tokens_reserved=usage.output_tokens_reserved,
                model_calls=usage.model_calls,
                retrieval_calls=usage.retrieval_calls,
                tool_calls=usage.tool_calls,
                steps=usage.steps,
                budget_limit=result.budget_limit,
                evidence_sufficient=result.evidence_sufficient,
            )
            return replace(result, telemetry=trace.reference)

    def _invoke(
        self, query: str, config: WorkflowConfig, filters: DenseFilter | None
    ) -> WorkflowResult:
        run = _RunContext(config, RunBudget(config.limits), filters)
        try:
            with tracing_context(enabled=False):
                state = self._graph.invoke(
                    {"query": query},
                    {"recursion_limit": config.limits.max_steps + 2},
                    context=run,
                )
        except GraphRecursionError:
            state = {
                "reason": AnswerReason.BUDGET_EXHAUSTED,
                "budget_limit": BudgetLimit.STEPS,
            }
        return self._result(state, run)

    def _result(self, state: WorkflowState, run: _RunContext) -> WorkflowResult:
        reason = state.get("reason")
        parsed = (
            state.get("parsed") if reason is None and state.get("completed") else None
        )
        generated, ranked, prompt = (
            state.get("generated"),
            state.get("reranked"),
            state.get("prompt"),
        )
        routes = state.get("retrieval_routes", ())
        mode = routes[-1].retrieval_mode if routes else None
        stages = tuple(run.budget.stages)

        def elapsed(node: str) -> float:
            return sum(stage.duration_ms for stage in stages if stage.node == node)

        trace = AnswerTrace(
            generated.model if generated else self.generator.model_id,
            mode or run.config.baseline.mode,
            len(state.get("hits", ())),
            len(prompt.evidence) if prompt else 0,
            prompt.byte_count if prompt else 0,
            elapsed("retrieve"),
            elapsed("rerank"),
            elapsed("generate"),
            ranked.status if ranked else RerankStatus.DISABLED,
            ranked.model_id if ranked else None,
            ranked.failure if ranked else None,
            generated.input_tokens if generated else None,
            generated.output_tokens if generated else None,
            state.get("generation_attempts", 0),
            prompt.version if prompt else PROMPT_VERSION,
        )
        tool = state.get("tool_result")
        if tool and tool.answer and reason is None and state.get("completed"):
            answer = Answer(AnswerStatus.ANSWERED, tool.answer, (), None, trace)
        elif parsed:
            answer = Answer(
                AnswerStatus.ANSWERED, parsed.answer, parsed.citations, None, trace
            )
        else:
            status = (
                AnswerStatus.ERROR
                if reason in _ERROR_REASONS
                else AnswerStatus.ABSTAINED
            )
            answer = Answer(
                status, None, (), reason or AnswerReason.INVALID_MODEL_OUTPUT, trace
            )
        return WorkflowResult(
            answer,
            state.get("decision"),
            routes,
            stages,
            run.config.limits,
            run.budget.usage(),
            state.get("budget_limit"),
            state.get("error"),
            state.get("evidence_sufficient"),
            AdaptiveTrace(
                state["plan"],
                state.get("searches", ()),
                state.get("bridge"),
                state.get("coverage"),
            )
            if "plan" in state
            else None,
            tuple(
                ContextSpan(c.chunk_id, c.document_id, c.char_start, c.char_end)
                for c in prompt.evidence
            )
            if prompt
            else (),
            tool,
            GroundingTrace(
                GROUNDING_VERSION,
                state.get("filtered_chunks", 0),
                state.get("relevance"),
                state.get("claim_checks", ()),
                state.get("judge_complete"),
                state.get("guard_violation"),
            )
            if run.config.verify_evidence
            else None,
        )
