import json
from dataclasses import replace

import pytest

pytest.importorskip(
    "langgraph", reason="install the agent extra for adaptive retrieval tests"
)

from test_baseline import make_hit
from test_workflow import nodes, run

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerReason,
    AnswerStatus,
    BaselineConfig,
)
from evaluation_driven_agentic_rag_system.generation.providers import GenerationResult
from evaluation_driven_agentic_rag_system.workflow.adaptive import (
    PlanKind,
    RetrievedBatch,
    SearchPurpose,
    SearchQuery,
    discover_bridge,
    expanded_query,
    merge_batches,
    plan_query,
)
from evaluation_driven_agentic_rag_system.workflow.budget import (
    BudgetLimit,
    WorkflowLimits,
)
from evaluation_driven_agentic_rag_system.workflow.graph import WorkflowConfig
from evaluation_driven_agentic_rag_system.workflow.routing import RoutingMode

BRIDGE_QUERY = (
    "Which Deployment field tells its ReplicaSet which Pods to manage? "
    "Then what happens when a Service has no such field?"
)


def hit(key, text, *, title, source=None):
    old = make_hit(key, text)
    chunk = replace(
        old.chunk, document_id=title, source=source or title + ".md", title=title
    )
    return replace(old, chunk=chunk)


DEPLOYMENT = hit(
    "deploy",
    "The Deployment's `.spec.selector` field defines which Pods its ReplicaSet manages.",
    title="Deployment",
)
SERVICE = hit(
    "svc",
    "When a Service has no selector, its EndpointSlices are not created automatically.",
    title="Service",
)
NOISE = hit("noise", "The API supports TLS.", title="Transport")


class ScriptedRetriever:
    def __init__(self, choose):
        self.choose = choose
        self.calls = []

    def search(self, query, *, mode, config, filters=None):
        self.calls.append((query, mode))
        return self.choose(query)


class CiteContext:
    model_id = "development-fixture"

    def __init__(self, *, cite_all=True):
        self.cite_all = cite_all
        self.prompts = []

    def generate_structured(
        self, prompt, config, *, schema, schema_name, deadline_timeout=None
    ):
        self.prompts.append(prompt)
        selected = prompt.evidence if self.cite_all else prompt.evidence[:1]
        text = json.dumps(
            {
                "status": "answered",
                "answer": "Fixture answer",
                "citation_ids": [citation.citation_id for citation in selected],
            }
        )
        return GenerationResult(text, self.model_id, finish_reason="stop")


def adaptive(**kwargs):
    return WorkflowConfig(adaptive_retrieval=True, **kwargs)


def test_expansion_preserves_negation_quotes_entities_and_limit():
    query = 'When does K8s not use "RRF" for `HPA` in v1.30?'
    assert expanded_query(query, 500) == query + " Kubernetes"
    assert expanded_query(query, len(query)) is None
    assert expanded_query("Does a CM mean database failover?", 500) is None


def test_clause_splits_preserve_user_text_and_quote_boundaries():
    plan = plan_query(
        "Which flag is named `a; then how to go` and how does NodePort work?"
    )
    assert plan.clauses == (
        "Which flag is named `a; then how to go`",
        "how does NodePort work?",
    )
    assert plan.kind == PlanKind.COMPOUND
    assert plan_query("Explain how SELECT sees snapshots.").kind == PlanKind.SINGLE
    assert plan_query("Compare ClusterIP versus NodePort").clauses == (
        "ClusterIP",
        "NodePort",
    )


def test_bridge_must_copy_a_term_and_return_distinct_second_source():
    retriever = ScriptedRetriever(
        lambda query: [SERVICE, DEPLOYMENT] if "`selector`" in query else [DEPLOYMENT]
    )
    generator = CiteContext()
    result = run(
        BRIDGE_QUERY, retriever=retriever, generator=generator, config=adaptive()
    )
    assert result.answer.status == AnswerStatus.ANSWERED
    assert [call[0] for call in retriever.calls] == [
        "Which Deployment field tells its ReplicaSet which Pods to manage",
        "what happens when a Service has no `selector`?",
    ]
    assert result.adaptive.bridge.identifier == ".spec.selector"
    assert result.adaptive.bridge.chunk_id == "deploy"
    assert result.adaptive.coverage.chunk_ids == ("deploy", "svc")
    assert [(s.purpose, s.text) for s in result.adaptive.searches][1][
        0
    ] == SearchPurpose.BRIDGE_FOLLOWUP
    assert len({item.source for item in result.answer.citations}) == 2
    assert result.answer.trace.prompt_version == "adaptive-multipart-v1"
    assert "Answer both parts" in generator.prompts[0].system
    assert generator.prompts[0].user.startswith(
        '{"question":' + json.dumps(BRIDGE_QUERY)
    )
    assert nodes(result).count("rerank") == 1


@pytest.mark.parametrize(
    "evidence",
    [
        NOISE,
        hit(
            "positive",
            "A Service uses a selector to find application pods.",
            title="Other Service",
        ),
        replace(SERVICE, chunk=replace(SERVICE.chunk, source=DEPLOYMENT.chunk.source)),
    ],
)
def test_bridge_rejects_missing_site_or_a_second_chunk_from_same_source(evidence):
    retriever = ScriptedRetriever(
        lambda query: [evidence] if "`selector`" in query else [DEPLOYMENT]
    )
    generator = CiteContext()
    result = run(
        BRIDGE_QUERY, retriever=retriever, generator=generator, config=adaptive()
    )
    assert result.answer.reason == AnswerReason.INSUFFICIENT_EVIDENCE
    assert result.adaptive.coverage.chunk_ids == ("deploy", None)
    assert not generator.prompts


def test_missing_bridge_identifier_never_uses_invented_followup():
    plain = hit(
        "deploy",
        "The Deployment field determines which Pods its ReplicaSet manages.",
        title="Deployment",
    )
    retriever = ScriptedRetriever(lambda _: [plain])
    result = run(BRIDGE_QUERY, retriever=retriever, config=adaptive())
    assert result.answer.reason == AnswerReason.INSUFFICIENT_EVIDENCE
    assert result.adaptive.bridge is None
    assert all(
        item.purpose != SearchPurpose.BRIDGE_FOLLOWUP
        for item in result.adaptive.searches
    )


def test_bridge_prefers_constraint_words_over_the_document_title():
    competing_fields = hit(
        "seed",
        "A Deployment uses a ReplicaSet to create multiple Pods, defined by `.spec.replicas`.\n"
        "The `.spec.selector` field tells the ReplicaSet which Pods it manages.",
        title="Deployment",
    )
    chosen = discover_bridge(
        "Which Deployment field tells its ReplicaSet which Pods to manage",
        [competing_fields],
    )
    assert chosen.identifier == ".spec.selector"


def test_bridge_budget_and_fitted_context_limits_are_independent():
    retriever = ScriptedRetriever(
        lambda query: [SERVICE] if "`selector`" in query else [DEPLOYMENT]
    )
    limited = run(
        BRIDGE_QUERY,
        retriever=retriever,
        config=adaptive(limits=WorkflowLimits(max_retrieval_calls=1)),
    )
    assert limited.budget_limit == BudgetLimit.RETRIEVAL_CALLS
    assert limited.usage.retrieval_calls == 1 and limited.usage.model_calls == 0
    truncated = run(
        BRIDGE_QUERY,
        retriever=retriever,
        config=adaptive(baseline=BaselineConfig(max_context_chunks=1)),
    )
    assert truncated.answer.reason == AnswerReason.CONTEXT_EXHAUSTED
    assert truncated.usage.retrieval_calls == 2 and truncated.usage.model_calls == 0
    assert truncated.adaptive.coverage.chunk_ids == ("deploy", None)


def test_compound_retrieval_fills_missing_clause_only():
    q = "Which Deployment manages Pods and how does a Service handle a selector?"
    retriever = ScriptedRetriever(
        lambda query: [DEPLOYMENT, SERVICE] if query.startswith("how") else [DEPLOYMENT]
    )
    result = run(q, retriever=retriever, generator=CiteContext(), config=adaptive())
    assert result.answer.status == AnswerStatus.ANSWERED
    assert [call[0] for call in retriever.calls] == [
        q,
        "how does a Service handle a selector?",
    ]
    assert result.adaptive.coverage.chunk_ids == ("deploy", "svc")
    assert [ref.chunk_id for ref in result.context] == ["deploy", "svc"]


def test_adaptive_stops_after_full_coverage_and_rejects_partial_citation():
    q = "Which Deployment manages Pods and how does a Service handle a selector?"
    result = run(
        q,
        retriever=ScriptedRetriever(lambda _: [DEPLOYMENT, SERVICE]),
        generator=CiteContext(cite_all=False),
        config=adaptive(),
    )
    assert result.usage.retrieval_calls == 1
    assert result.answer.reason == AnswerReason.INSUFFICIENT_EVIDENCE
    assert result.error == "citations_missing_required_part"


def test_hit_without_lexical_support_can_trigger_expansion():
    openapi = hit("k", "A Kubernetes deployment manages Pods.", title="Deployment")
    retriever = ScriptedRetriever(
        lambda q: [openapi] if q.endswith("Kubernetes") else [NOISE]
    )
    result = run(
        "How does K8s manage Pods?",
        retriever=retriever,
        generator=CiteContext(),
        config=adaptive(),
    )
    assert result.answer.status == AnswerStatus.ANSWERED
    assert result.adaptive.searches[1].purpose == SearchPurpose.EXPANSION
    assert result.adaptive.coverage.chunk_ids == ("k",)


def test_disabled_and_fixed_paths_keep_m5_queries_and_behavior():
    retriever = ScriptedRetriever(lambda _: [DEPLOYMENT])
    for config in (WorkflowConfig(), adaptive(routing=RoutingMode.FIXED)):
        result = run(BRIDGE_QUERY, retriever=retriever, config=config)
        assert result.adaptive is None
        assert result.usage.retrieval_calls == 1
        assert "plan_queries" not in nodes(result)
    assert all(call[0] == BRIDGE_QUERY for call in retriever.calls)


def test_multi_query_fusion_returns_one_copy_per_chunk():
    batches = [
        RetrievedBatch(SearchQuery("A", SearchPurpose.ORIGINAL), (NOISE, DEPLOYMENT)),
        RetrievedBatch(SearchQuery("B", SearchPurpose.CLAUSE), (SERVICE, DEPLOYMENT)),
    ]
    merged = merge_batches(batches, k=60)
    assert [hit.chunk.chunk_id for hit in merged] == ["deploy", "noise", "svc"]
    assert merged[0].score == pytest.approx(2 / 62)
