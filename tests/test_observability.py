import json
from datetime import date
from decimal import Decimal
from hashlib import sha256

import pytest

from evaluation_driven_agentic_rag_system.observability.pricing import (
    TokenPrice,
    load_prices,
)
from evaluation_driven_agentic_rag_system.observability.tracing import (
    Telemetry,
    model_usage,
    span,
)


def test_trace_is_content_free_and_has_actual_cost_inputs(tmp_path):
    path = tmp_path / "traces.jsonl"
    price = TokenPrice("hosted", date(2026, 1, 4), Decimal(2), Decimal(8))
    with Telemetry(path, prices={"test-model": price}).request("agent") as request:
        request.root.note(
            status="answered",
            query="PRIVATE_PATTERN",
            output="PRIVATE_RESPONSE",
            route="hybrid",
            reason="this error contains credential=PRIVATE",
            model="sk-example-secret",
            prompt_bytes=2000,
            input_tokens_charged=2100,
        )
        with span("generate") as parent, span("model_call", kind="generation") as child:
            child.note(prompt="untrusted raw text", input_tokens=500_000)
            model_usage(
                child,
                model="test-model",
                input_tokens=100,
                output_tokens=50,
                attempts=1,
                success=True,
            )
    raw = path.read_text()
    assert "PRIVATE" not in raw and "sk-example" not in raw and "untrusted" not in raw
    logged = json.loads(raw)
    assert logged["trace_id"] == request.reference.trace_id
    assert logged["request_id"] == request.reference.request_id
    assert logged["remote_status"] == "disabled"
    assert logged["attributes"]["model"] == logged["attributes"]["reason"] == "redacted"
    assert logged["path"] == ["generate"]
    generation = logged["spans"][-1]
    assert generation["parent_id"] == parent.id
    assert generation["attributes"]["input_tokens"] == 100
    assert generation["attributes"]["price_date"] == "2026-01-04"
    assert generation["attributes"]["input_rate_usd_per_million"] == "2"
    assert generation["start_ns"] <= generation["end_ns"]
    assert Decimal(logged["cost"]["estimated_api_cost_usd"]) == Decimal("0.0006")
    assert logged["cost"]["actual_api_charge_usd"] is None


def test_missing_usage_and_retries_keep_total_unknown_with_known_subtotal(tmp_path):
    path = tmp_path / "mixed.jsonl"
    with Telemetry(
        path,
        prices={
            "hosted": TokenPrice("hosted", date(2026, 1, 4), Decimal(1), Decimal(4)),
            "fixture": TokenPrice("local", date(2026, 1, 4)),
        },
    ).request("agent"):
        for model, tokens, attempts in [
            ("hosted", 100, 2),
            ("hosted", None, 1),
            ("fixture", None, 1),
        ]:
            with span("model_call", kind="generation") as item:
                model_usage(
                    item,
                    model=model,
                    input_tokens=tokens,
                    output_tokens=tokens,
                    attempts=attempts,
                    success=True,
                )
    record = json.loads(path.read_text())
    assert record["cost"]["estimated_api_cost_usd"] is None
    assert Decimal(record["cost"]["known_subtotal_usd"]) == Decimal("0.0005")
    assert record["cost"]["unpriced_calls"] == 1
    assert record["spans"][-1]["estimated_api_cost_usd"] == "0"
    assert record["spans"][-1]["cost_complete"]


@pytest.mark.parametrize("rate", [-1, "NaN", "Infinity", True])
def test_invalid_prices_fail_validation(tmp_path, rate):
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "currency": "USD",
                "models": {
                    "example": {
                        "billing": "hosted",
                        "effective_on": "2026-01-01",
                        "input_per_million": rate,
                        "output_per_million": 1,
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Token rates"):
        load_prices(path)


def test_failed_remote_sink_and_sampled_out_paths_keep_local_trace(tmp_path):
    class Offline:
        def publish(self, trace):
            raise RuntimeError("PRIVATE_URL_AND_KEYS")

    path = tmp_path / "traces.jsonl"
    for rate in (1.0, 0.0):
        with (
            Telemetry(path, sample_rate=rate, backend=Offline()).request("agent"),
            span("abstain"),
        ):
            pass
    raw = path.read_text()
    assert "PRIVATE" not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    assert [row["remote_status"] for row in records] == ["failed", "sampled_out"]
    assert len({row["trace_id"] for row in records}) == 2
    assert all(row["cost"]["estimated_api_cost_usd"] == "0" for row in records)


def test_score_attachment_checks_digest_and_preserves_true_zero(tmp_path):
    pytest.importorskip(
        "httpx", reason="install the rag extra for Langfuse score tests"
    )
    from evaluation_driven_agentic_rag_system.observability.scores import ragas_scores

    trace = "aa" * 16
    answers, scores = tmp_path / "answers.json", tmp_path / "metrics.json"
    answers.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "answers",
                "dataset_sha256": "dataset",
                "created_at": "2026-12-14T01:00:00+00:00",
                "rows": [
                    {"id": "first", "trace_id": trace, "answer": "PRIVATE"},
                    {"id": "second"},
                ],
            }
        )
    )
    result = {
        "schema_version": 1,
        "kind": "ragas",
        "dataset_sha256": "dataset",
        "answer_run_sha256": sha256(answers.read_bytes()).hexdigest(),
        "scores": {
            "first": {
                "faithfulness": {"score": 0.0, "status": "ok"},
                "factual_correctness": {"score": None, "status": "timeout"},
            },
            "second": {"faithfulness": {"score": 0.9, "status": "ok"}},
        },
    }
    scores.write_text(json.dumps(result))
    batch = ragas_scores(answers, scores)
    assert batch.missing_score == batch.missing_trace == 1
    assert len(batch.scores) == 1 and batch.scores[0]["value"] == 0
    assert batch.scores[0]["traceId"] == trace
    assert batch.scores[0]["name"] == "ragas.faithfulness"
    assert "PRIVATE" not in json.dumps(batch.scores)
    assert batch.scores == ragas_scores(answers, scores).scores
    answers.write_text(answers.read_text() + "\n")
    with pytest.raises(ValueError, match="exact answer run"):
        ragas_scores(answers, scores)


def test_langfuse_wire_payload_readback_and_partial_export(tmp_path):
    httpx = pytest.importorskip(
        "httpx", reason="install the rag extra for Langfuse tests"
    )
    from evaluation_driven_agentic_rag_system.observability.langfuse import (
        Langfuse,
        LangfuseSettings,
    )

    calls = []
    score = {
        "id": "example-score",
        "traceId": "aa" * 16,
        "name": "ragas.faithfulness",
        "value": 0.25,
        "dataType": "NUMERIC",
    }

    def handler(request):
        calls.append(request)
        assert request.headers["authorization"].startswith("Basic ")
        if request.url.path.endswith("/otel/v1/traces"):
            wire = json.loads(request.content)
            spans = wire["resourceSpans"][0]["scopeSpans"][0]["spans"]
            assert spans[0]["traceId"] == spans[1]["traceId"]
            assert spans[0]["spanId"] == spans[1]["parentSpanId"]
            assert request.headers["x-langfuse-ingestion-version"] == "4"
            return httpx.Response(200, json={"partialSuccess": {"rejectedSpans": "1"}})
        if request.method == "POST":
            assert request.url.path == "/api/public/scores"
            assert json.loads(request.content) == [score]
            return httpx.Response(201, json={"ids": [score["id"]]})
        assert request.url.path == "/api/public/v3/scores"
        assert request.url.params["id"] == score["id"]
        assert request.url.params["fields"] == "core,subject"
        # A score on a different trace is never reported as a confirmed write.
        observed = {key: value for key, value in score.items() if key != "traceId"}
        observed["subject"] = {
            "kind": "trace",
            "id": score["traceId"] if len(calls) > 3 else "bb" * 16,
        }
        return httpx.Response(
            200,
            json={"data": [observed]},
        )

    settings = LangfuseSettings("http://127.0.0.1:17710", "pk-test", "sk-test")
    backend = Langfuse(settings, transport=httpx.MockTransport(handler))
    path = tmp_path / "traces.jsonl"
    try:
        with (
            Telemetry(path, backend=backend).request("agent"),
            span("retrieve", kind="retriever"),
        ):
            pass
        assert json.loads(path.read_text())["remote_status"] == "partial"
        backend.post_scores([score])
        assert not backend.verify_scores([score], wait_seconds=0)
        assert backend.verify_scores([score], wait_seconds=0) == {score["id"]}
    finally:
        backend.close()


def test_graph_trace_accounts_for_router_and_generator_calls(tmp_path):
    pytest.importorskip(
        "langgraph", reason="install the agent extra for graph telemetry"
    )
    from test_workflow import Provider, Retriever

    from evaluation_driven_agentic_rag_system.workflow.graph import (
        AgenticRAG,
        WorkflowConfig,
    )
    from evaluation_driven_agentic_rag_system.workflow.routing import RoutingMode

    path = tmp_path / "traces.jsonl"
    graph = AgenticRAG(Retriever(), Provider(), telemetry=Telemetry(path))
    try:
        outcome = graph.invoke(
            "What is PRIVATE_QUERY?", config=WorkflowConfig(routing=RoutingMode.MODEL)
        )
    finally:
        graph.close()
    raw = path.read_text()
    assert "PRIVATE_QUERY" not in raw
    result = json.loads(raw)
    assert result["trace_id"] == outcome.telemetry.trace_id
    assert result["attributes"]["model_calls"] == 2
    assert result["attributes"]["input_tokens"] == 100
    assert result["attributes"]["output_tokens"] == 10
    assert result["attributes"]["input_tokens_charged"] > 100
    assert result["path"] == [stage.node for stage in outcome.stages]
    model_spans = [item for item in result["spans"] if item["kind"] == "generation"]
    assert [item["attributes"]["schema"] for item in model_spans] == [
        "retrieval_route",
        "baseline_answer",
    ]
