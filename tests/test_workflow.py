import json
from dataclasses import replace
from threading import Event
from time import monotonic

import pytest

pytest.importorskip("langgraph", reason="install the agent extra for workflow tests")

from test_baseline import FixtureReranker, make_hit

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerReason,
    AnswerStatus,
    BaselineConfig,
)
from evaluation_driven_agentic_rag_system.generation.providers import (
    GenerationError,
    GenerationResult,
    MockGenerator,
)
from evaluation_driven_agentic_rag_system.retrieval.dense import IndexNotReady
from evaluation_driven_agentic_rag_system.retrieval.hybrid import RetrievalMode
from evaluation_driven_agentic_rag_system.retrieval.rerank import RerankStatus
from evaluation_driven_agentic_rag_system.workflow.budget import (
    BudgetLimit,
    WorkflowLimits,
)
from evaluation_driven_agentic_rag_system.workflow.graph import (
    AgenticRAG,
    WorkflowConfig,
)
from evaluation_driven_agentic_rag_system.workflow.routing import (
    QueryClass,
    Route,
    RoutingMode,
)


class Retriever:
    def __init__(self, missing=()):
        self.calls = []
        self.missing = missing

    def search(self, query, *, mode, config, filters=None):
        self.calls.append((query, mode))
        if mode in self.missing:
            return []
        return [make_hit("one", "Read committed uses a statement snapshot.")]


class Provider:
    model_id = "fixture-router"

    def __init__(self, route='{"route":"dense"}', *, input_tokens=50, output_tokens=5):
        self.route = route
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.calls = []

    def generate_structured(
        self, prompt, config, *, schema, schema_name, deadline_timeout=None
    ):
        self.calls.append(
            (schema_name, config.max_output_tokens, deadline_timeout, schema)
        )
        if schema_name == "retrieval_route":
            if isinstance(self.route, GenerationError):
                raise self.route
            text = self.route
        else:
            text = json.dumps(
                {
                    "status": "answered",
                    "answer": "A statement snapshot.",
                    "citation_ids": [prompt.evidence[0].citation_id],
                }
            )
        return GenerationResult(
            text, self.model_id, self.input_tokens, self.output_tokens, "stop"
        )


def run(query, *, retriever=None, generator=None, config=None, reranker=None):
    graph = AgenticRAG(
        Retriever() if retriever is None else retriever,
        MockGenerator() if generator is None else generator,
        reranker,
    )
    try:
        return graph.invoke(query, config=config or WorkflowConfig())
    finally:
        graph.close()


def nodes(result):
    return tuple(stage.node for stage in result.stages)


FULL_PATH = (
    "validate_input",
    "classify_query",
    "select_route",
    "retrieve",
    "rerank",
    "assess_evidence",
    "build_context",
    "generate",
    "verify_citations",
    "validate_output",
)


@pytest.mark.parametrize(
    ("query", "category", "route"),
    [
        ("What is `ERR_TIMEOUT`?", QueryClass.EXACT, Route.BM25),
        ("Why am I seeing ECONNREFUSED?", QueryClass.EXACT, Route.BM25),
        ("Why do transaction snapshots differ?", QueryClass.CONCEPTUAL, Route.DENSE),
        (
            "Compare Read Committed versus Serializable",
            QueryClass.COMPARISON,
            Route.HYBRID_RERANK,
        ),
        (
            "Describe PostgreSQL transaction isolation",
            QueryClass.DOCUMENTATION,
            Route.HYBRID,
        ),
    ],
)
def test_deterministic_paths_and_citations(query, category, route):
    result = run(query, reranker=FixtureReranker([2.0]))
    assert result.decision.query_class == category
    assert result.decision.route == route
    assert result.retrieval_routes == (route,)
    assert nodes(result) == FULL_PATH
    assert result.answer.status == AnswerStatus.ANSWERED
    assert result.answer.citations[0].chunk_id == "one"
    assert result.answer.trace.rerank_status == (
        RerankStatus.APPLIED if route == Route.HYBRID_RERANK else RerankStatus.DISABLED
    )
    assert result.evidence_sufficient is True


@pytest.mark.parametrize(
    ("query", "category", "route", "reason"),
    [
        (
            "How do I fix it?",
            QueryClass.AMBIGUOUS,
            Route.CLARIFY,
            AnswerReason.AMBIGUOUS_QUERY,
        ),
        (
            "Write a poem about the ocean",
            QueryClass.UNSUPPORTED,
            Route.ABSTAIN,
            AnswerReason.UNSUPPORTED_QUERY,
        ),
        (
            "Check my cluster status",
            QueryClass.TOOLS_REQUIRED,
            Route.TOOLS_REQUIRED,
            AnswerReason.TOOLS_REQUIRED,
        ),
    ],
)
def test_terminal_queries_use_policy_before_router_tool_or_retrieval(
    query, category, route, reason
):
    provider = Provider()
    retriever = Retriever()
    result = run(
        query,
        retriever=retriever,
        generator=provider,
        config=WorkflowConfig(routing=RoutingMode.MODEL),
    )
    assert result.decision.query_class == category
    assert result.decision.route == route and result.decision.source == "policy"
    assert result.answer.reason == reason
    assert nodes(result) == (
        "validate_input",
        "classify_query",
        "select_route",
        "abstain",
    )
    assert not retriever.calls and not provider.calls


def test_fixed_uses_requested_order_and_has_no_retrieval_fallback():
    result = run(
        "Why do snapshots differ?",
        retriever=Retriever(missing={RetrievalMode.BM25}),
        config=WorkflowConfig(
            routing=RoutingMode.FIXED, baseline=BaselineConfig(mode=RetrievalMode.BM25)
        ),
    )
    assert result.decision.source == "fixed" and result.decision.route == Route.BM25
    assert result.answer.reason == AnswerReason.NO_EVIDENCE
    assert result.retrieval_routes == (Route.BM25,)


def test_model_route_uses_schema_and_charges_both_calls():
    model = Provider('{"route":"dense"}')
    result = run(
        "Find `ERR_TIMEOUT`",
        generator=model,
        config=WorkflowConfig(routing=RoutingMode.MODEL),
    )
    assert result.decision.source == "model"
    assert (
        result.decision.route == Route.DENSE
        and result.decision.query_class == QueryClass.EXACT
    )
    assert nodes(result) == FULL_PATH
    assert [c[0] for c in model.calls] == ["retrieval_route", "baseline_answer"]
    assert "hybrid_rerank" not in model.calls[0][3]["properties"]["route"]["enum"]
    assert result.usage.model_calls == 2
    assert (
        result.usage.reported_input_tokens,
        result.usage.reported_output_tokens,
    ) == (100, 10)


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ("bad json", "malformed_route"),
        ('{"route":"shell"}', "unknown_route"),
        ('{"route":"dense","tool":"external"}', "invalid_route_schema"),
        ('{"route":"dense","route":"bm25"}', "invalid_route_schema"),
        ('{"route":"hybrid_rerank"}', "reranker_unavailable"),
        (GenerationError("synthetic failure", 1), "router_unavailable"),
    ],
)
def test_invalid_model_routes_fall_back_to_deterministic(raw, why):
    result = run(
        "Find `ERR_TIMEOUT`",
        generator=Provider(raw),
        config=WorkflowConfig(routing=RoutingMode.MODEL),
    )
    assert (
        result.decision.route,
        result.decision.source,
        result.decision.fallback_reason,
    ) == (
        Route.BM25,
        "deterministic",
        why,
    )
    assert result.answer.status == AnswerStatus.ANSWERED
    assert result.usage.model_calls == 2


def test_model_terminal_route_never_retrieves():
    result = run(
        "Describe this service",
        generator=Provider('{"route":"abstain"}'),
        config=WorkflowConfig(routing=RoutingMode.MODEL),
    )
    assert (
        result.decision.source == "model"
        and result.answer.reason == AnswerReason.UNSUPPORTED_QUERY
    )
    assert result.usage.model_calls == 1 and result.usage.retrieval_calls == 0


def test_empty_exact_run_retries_hybrid_once():
    result = run(
        "Find `ERR_TIMEOUT`", retriever=Retriever(missing={RetrievalMode.BM25})
    )
    assert result.retrieval_routes == (Route.BM25, Route.HYBRID)
    assert (
        nodes(result).count("retrieve") == 2
        and nodes(result).count("assess_evidence") == 2
    )
    assert (
        result.answer.status == AnswerStatus.ANSWERED and result.usage.model_calls == 1
    )
    assert result.decision.route == Route.BM25


@pytest.mark.parametrize(
    ("overrides", "limit", "retrieval_calls", "model_calls"),
    [
        ({"max_steps": 1}, BudgetLimit.STEPS, 0, 0),
        ({"max_steps": 9}, BudgetLimit.STEPS, 1, 1),
        ({"max_retrieval_calls": 0}, BudgetLimit.RETRIEVAL_CALLS, 0, 0),
        ({"max_model_calls": 0}, BudgetLimit.MODEL_CALLS, 1, 0),
        ({"max_input_tokens": 5}, BudgetLimit.INPUT_TOKENS, 1, 0),
        ({"max_output_tokens": 0}, BudgetLimit.OUTPUT_TOKENS, 1, 0),
    ],
)
def test_each_limit_abstains_and_leaves_a_bounded_trace(
    overrides, limit, retrieval_calls, model_calls
):
    limits = replace(WorkflowLimits(), **overrides)
    outcome = run("Explain transaction snapshots", config=WorkflowConfig(limits=limits))
    assert (
        outcome.answer.reason == AnswerReason.BUDGET_EXHAUSTED
        and outcome.budget_limit == limit
    )
    assert outcome.usage.steps == len(outcome.stages) <= limits.max_steps
    assert (
        outcome.usage.retrieval_calls == retrieval_calls
        and outcome.usage.model_calls == model_calls
    )
    assert nodes(outcome)[-1] == "abstain"


def test_retrieval_fallback_respects_global_call_limit():
    result = run(
        "Find `ERR_TIMEOUT`",
        retriever=Retriever(missing={RetrievalMode.BM25}),
        config=WorkflowConfig(limits=WorkflowLimits(max_retrieval_calls=1)),
    )
    assert result.budget_limit == BudgetLimit.RETRIEVAL_CALLS
    assert result.usage.retrieval_calls == 1 and result.usage.model_calls == 0
    assert result.retrieval_routes == (Route.BM25,)


def test_output_cap_and_provider_overage_are_checked():
    provider = Provider(output_tokens=11)
    result = run(
        "Explain transaction snapshots",
        generator=provider,
        config=WorkflowConfig(limits=WorkflowLimits(max_output_tokens=10)),
    )
    assert provider.calls[0][1] == 10
    assert result.budget_limit == BudgetLimit.OUTPUT_TOKENS
    assert (
        result.usage.output_tokens_reserved == 10
        and result.usage.reported_output_tokens == 11
    )
    assert result.answer.trace.generation_attempts == 1


def test_provider_reported_input_overage_stops_citation_resolution():
    result = run("Explain transaction snapshots", generator=Provider(input_tokens=9000))
    assert result.budget_limit == BudgetLimit.INPUT_TOKENS
    assert result.usage.reported_input_tokens == 9000
    assert "verify_citations" not in nodes(result)


def test_model_call_budget_covers_router_and_answer():
    provider = Provider()
    result = run(
        "Explain transaction snapshots",
        generator=provider,
        config=WorkflowConfig(
            routing=RoutingMode.MODEL, limits=WorkflowLimits(max_model_calls=1)
        ),
    )
    assert result.budget_limit == BudgetLimit.MODEL_CALLS
    assert len(provider.calls) == result.usage.model_calls == 1


def test_duration_expires_during_retrieval_without_starting_generation():
    started, release = Event(), Event()

    class BlockingRetriever:
        def search(self, *args, **kwargs):
            started.set()
            release.wait(3)
            return []

    before = monotonic()
    try:
        result = run(
            "Explain transaction snapshots",
            retriever=BlockingRetriever(),
            config=WorkflowConfig(limits=WorkflowLimits(max_duration_seconds=0.2)),
        )
        elapsed = monotonic() - before
    finally:
        release.set()
    assert started.is_set()
    assert elapsed < 1.5
    assert result.budget_limit == BudgetLimit.DURATION
    assert result.usage.retrieval_calls == 1 and result.usage.model_calls == 0
    assert nodes(result)[-2:] == ("retrieve", "abstain")


@pytest.mark.parametrize(
    "query", [" ", "a\x00b", "\ud800", "x" * 2049, " " * 2048 + "x"]
)
def test_invalid_input_stops_before_work(query):
    result = run(query)
    assert result.answer.reason == AnswerReason.INVALID_QUERY
    assert nodes(result) == ("validate_input", "abstain")


def test_expected_retrieval_failure_returns_structured_error():
    class BadRetriever:
        def search(self, *args, **kwargs):
            raise IndexNotReady("private data")

    result = run("Explain transaction snapshots", retriever=BadRetriever())
    assert result.answer.status == AnswerStatus.ERROR
    assert (
        result.answer.reason == AnswerReason.RETRIEVAL_FAILED
        and result.error == "IndexNotReady"
    )
    assert result.usage.model_calls == 0


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (
            '{"status":"answered","answer":"Fabricated [S9]","citation_ids":["S9"]}',
            AnswerReason.INVALID_MODEL_OUTPUT,
        ),
        (
            '{"status":"insufficient_evidence","answer":"","citation_ids":[]}',
            AnswerReason.INSUFFICIENT_EVIDENCE,
        ),
    ],
)
def test_graph_citation_checks_terminate_before_validated_answer(text, reason):
    class InvalidProvider(Provider):
        def generate_structured(self, *args, **kwargs):
            return GenerationResult(text, self.model_id, 40, 8, "stop")

    outcome = run("Explain transaction snapshots", generator=InvalidProvider())
    assert outcome.answer.reason == reason
    assert nodes(outcome)[-2:] == ("verify_citations", "abstain")
    assert not outcome.answer.citations


def test_baseline_prompt_limit_abstains_without_generation():
    result = run(
        "Explain transaction snapshots",
        config=WorkflowConfig(
            baseline=BaselineConfig(max_prompt_bytes=10),
        ),
    )
    assert result.answer.reason == AnswerReason.CONTEXT_EXHAUSTED
    assert nodes(result)[-2:] == ("build_context", "abstain")
    assert result.usage.model_calls == 0


def test_adaptive_empty_hybrid_retry_ends_even_with_more_calls_available():
    result = run(
        "Find `ERR_TIMEOUT`",
        retriever=Retriever(missing=set(RetrievalMode)),
        config=WorkflowConfig(limits=WorkflowLimits(max_retrieval_calls=10)),
    )
    assert result.retrieval_routes == (Route.BM25, Route.HYBRID)
    assert result.answer.reason == AnswerReason.NO_EVIDENCE
    assert result.usage.retrieval_calls == 2 and result.usage.model_calls == 0


def test_deadline_during_generation_preserves_attempt_count():
    started, release = Event(), Event()

    class BlockingProvider(Provider):
        def generate_structured(self, *args, **kwargs):
            started.set()
            release.wait(3)
            return super().generate_structured(*args, **kwargs)

    try:
        result = run(
            "Explain transaction snapshots",
            generator=BlockingProvider(),
            config=WorkflowConfig(limits=WorkflowLimits(max_duration_seconds=0.3)),
        )
    finally:
        release.set()
    assert started.is_set() and result.budget_limit == BudgetLimit.DURATION
    assert result.answer.trace.generation_attempts == result.usage.model_calls == 1
    assert nodes(result)[-2:] == ("generate", "abstain")


def test_success_can_use_last_step_for_output_validation():
    result = run(
        "Explain transaction snapshots",
        config=WorkflowConfig(limits=WorkflowLimits(max_steps=len(FULL_PATH))),
    )
    assert result.answer.status == AnswerStatus.ANSWERED and nodes(result) == FULL_PATH
    assert result.usage.steps == result.limits.max_steps
