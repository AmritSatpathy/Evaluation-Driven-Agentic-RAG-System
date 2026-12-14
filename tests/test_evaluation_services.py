import json
import os
from hashlib import file_digest, sha256
from time import monotonic, sleep
from uuid import uuid4

import pytest

pytest.importorskip(
    "langgraph", reason="install the agent extra for retrieval evaluation"
)

from test_dense_services import _asset, _serve

from evaluation_driven_agentic_rag_system.cli import main
from evaluation_driven_agentic_rag_system.evaluation.dataset import Split, load_dataset
from evaluation_driven_agentic_rag_system.evaluation.runs import (
    evaluate_answers,
    evaluate_retrieval,
)
from evaluation_driven_agentic_rag_system.generation.providers import MockGenerator
from evaluation_driven_agentic_rag_system.ingestion.models import ChunkConfig
from evaluation_driven_agentic_rag_system.ingestion.sources import (
    DocumentIngestion,
    load_manifest,
)
from evaluation_driven_agentic_rag_system.ingestion.store import CorpusStore
from evaluation_driven_agentic_rag_system.observability.langfuse import (
    Langfuse,
    LangfuseSettings,
)
from evaluation_driven_agentic_rag_system.retrieval.dense import (
    DenseFilter,
    QdrantDenseIndex,
)
from evaluation_driven_agentic_rag_system.retrieval.embeddings import FastEmbedProvider
from evaluation_driven_agentic_rag_system.retrieval.hybrid import (
    QdrantRetriever,
    RetrievalConfig,
)
from evaluation_driven_agentic_rag_system.workflow.graph import (
    AgenticRAG,
    WorkflowConfig,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def pinned_snapshot(tmp_path):
    snapshot = tmp_path / "quartz.md"
    fact = "The Quartz readiness probe uses GET /status."
    snapshot.write_text(fact)
    official = tmp_path / "sources.json"
    official.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "corpus_version": "fixture-v1",
                "documents": [
                    {
                        "filename": snapshot.name,
                        "source": "https://example.test/quartz.md",
                        "version": "1",
                        "format": "markdown",
                        "title": "Quartz",
                        "domain": "fixture",
                        "expected_sha256": sha256(snapshot.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    manifest = {
        "schema_version": 1,
        "version": "fixture-v1",
        "source_manifest": official.name,
        "source_manifest_sha256": sha256(official.read_bytes()).hexdigest(),
        "splits": {},
    }
    for split, question in [
        (Split.DEVELOPMENT, "Which route does the Quartz readiness probe use?"),
        (Split.VALIDATION, "How many customers are in my account?"),
        (Split.TEST, "Which horse won my race last month?"),
    ]:
        row = {
            "id": split,
            "family": split,
            "category": "exact" if split == Split.DEVELOPMENT else "unanswerable",
            "query": question,
            "expected": "answer" if split == Split.DEVELOPMENT else "abstain",
            "review_status": "unreviewed",
        }
        if split == Split.DEVELOPMENT:
            row.update(
                reference=fact,
                evidence=[
                    {"source": snapshot.name, "anchor": "probe uses GET /status"}
                ],
            )
        file = tmp_path / f"{split}.jsonl"
        file.write_text(json.dumps(row) + "\n")
        manifest["splits"][split] = {
            "file": file.name,
            "sha256": sha256(file.read_bytes()).hexdigest(),
        }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(manifest))
    return path


def test_pinned_qdrant_retrieval_and_workflow_observations(tmp_path, pinned_snapshot):
    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    model = _asset("RAG_TEST_MODEL_DIR")
    dataset = load_dataset(pinned_snapshot)
    store = CorpusStore(tmp_path / "catalog.sqlite")
    ingestion = DocumentIngestion(store)
    ingestion.ingest_approved(
        load_manifest(tmp_path / "sources.json")[0],
        ChunkConfig(),
        snapshot_dir=tmp_path,
    )

    with _serve(qdrant, tmp_path) as client:
        index = QdrantDenseIndex(store, client, FastEmbedProvider(model))
        index.sync(enable_bm25=True)
        retriever = QdrantRetriever(index)
        retrieval = evaluate_retrieval(
            dataset,
            Split.DEVELOPMENT,
            retriever,
            RetrievalConfig(exact=True),
            cutoff=5,
            seed=42,
        )
        assert set(retrieval["summary"]) == {"bm25", "dense", "hybrid"}
        assert all(row["passage"]["recall"] == 1 for row in retrieval["rows"])
        assert all(
            row["document"]["known_precision"] == 0.2 for row in retrieval["rows"]
        )
        assert retrieval["unreachable_labels"] == {}
        graph = AgenticRAG(retriever, MockGenerator())
        try:
            answer = evaluate_answers(
                dataset,
                Split.DEVELOPMENT,
                retriever,
                graph,
                WorkflowConfig(),
                DenseFilter(),
                seed=42,
            )
        finally:
            graph.close()
        assert answer["corpus_fingerprint"] == retrieval["corpus_fingerprint"]
        recorded = answer["rows"][0]
        assert recorded["citation_validity"] == recorded["known_citation_recall"] == 1
        assert recorded["contexts"][0]["text"] == (tmp_path / "quartz.md").read_text()
        assert "reference" not in recorded

        unpinned = tmp_path / "contaminated.md"
        unpinned.write_text(
            "An evaluation question accidentally indexed in this corpus."
        )
        ingestion.ingest_file(unpinned, "1", ChunkConfig())
        index.sync(enable_bm25=True)
        with pytest.raises(ValueError, match="exact pinned set"):
            evaluate_retrieval(
                dataset,
                Split.DEVELOPMENT,
                retriever,
                RetrievalConfig(),
                cutoff=1,
                seed=42,
            )


def test_live_langfuse_trace_and_ragas_score(
    tmp_path, pinned_snapshot, monkeypatch, capsys
):
    for variable in ("BASE_URL", "PUBLIC_KEY", "SECRET_KEY"):
        if not (value := os.getenv(f"RAG_TEST_LANGFUSE_{variable}")):
            pytest.skip("Set RAG_TEST_LANGFUSE_BASE_URL, PUBLIC_KEY and SECRET_KEY")
        monkeypatch.setenv(f"LANGFUSE_{variable}", value)
    pytest.importorskip("ragas")
    from test_baseline_services import serve_local_generation

    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    model = _asset("RAG_TEST_MODEL_DIR")
    llama = _asset("RAG_TEST_LLAMA_BINARY")
    # This opt-in test has its own model asset so existing model-quality gates
    # can continue to use the Qwen checkpoint they were written for.
    generator = _asset("RAG_TEST_OBSERVABILITY_MODEL")
    with generator.open("rb") as file:
        revision = f"sha256:{file_digest(file, 'sha256').hexdigest()}"
    settings = LangfuseSettings.from_environment()
    assert settings is not None
    db = tmp_path / "catalog.sqlite"
    trace_log = tmp_path / "traces.jsonl"
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "currency": "USD",
                "models": {
                    "qwen-local": {"billing": "local", "effective_on": "2026-12-14"}
                },
            }
        )
    )

    def cli(*args):
        main([str(arg) for arg in args])
        return json.loads(capsys.readouterr().out)

    def save(name, result):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        return path

    cli(
        "--db",
        db,
        "ingest-corpus",
        tmp_path / "sources.json",
        "--snapshot-dir",
        tmp_path,
    )
    with (
        _serve(qdrant, tmp_path) as client,
        serve_local_generation(llama, generator, tmp_path) as generation_url,
    ):
        index_args = ("--qdrant-url", client.init_options["url"], "--model-dir", model)
        cli("--db", db, "retrieval-index", *index_args)
        run = cli(
            "--db",
            db,
            "eval-answers",
            pinned_snapshot,
            *index_args,
            "--provider",
            "openai-compatible",
            "--generation-url",
            generation_url,
            "--generation-model",
            "qwen-local",
            "--generation-revision",
            revision,
            "--openai-send-seed",
            "--exact",
            "--context-chunks",
            1,
            "--routing",
            "fixed",
            "--langfuse",
            "--trace-log",
            trace_log,
            "--token-prices",
            prices,
        )
        answers = save("answers", run)
        scored = cli(
            "eval-ragas",
            pinned_snapshot,
            answers,
            "--model-dir",
            model,
            "--evaluator-url",
            generation_url,
            "--evaluator-model",
            "qwen-local",
            "--evaluator-revision",
            revision,
            "--metric",
            "context_recall",
        )
        scores = save("ragas", scored)
    observation = scored["scores"]["development"]["context_recall"]
    assert observation["status"] == "ok", observation
    assert 0 <= observation["score"] <= 1
    raw_log = trace_log.read_text()
    trace = json.loads(raw_log)
    assert trace["remote_status"] == "accepted"
    trace_id = run["rows"][0]["trace_id"]
    assert trace["trace_id"] == trace_id
    assert trace["request_id"] == run["rows"][0]["request_id"]
    assert trace["cost"]["estimated_api_cost_usd"] == "0"
    assert trace["cost"]["actual_api_charge_usd"] is None
    assert "Quartz" not in raw_log

    backend = Langfuse(settings)
    try:
        deadline = monotonic() + 45
        names = {row["name"] for row in trace["spans"]}
        while True:
            observations = backend.observations(trace_id)
            if {
                item["name"] for item in observations
            } >= names or monotonic() >= deadline:
                break
            sleep(0.5)
        assert {item["name"] for item in observations} >= names
        assert {
            "select_route",
            "retrieve",
            "qdrant_bm25",
            "qdrant_dense",
            "generate",
            "verify_citations",
        } <= names
        spans = {item["id"]: item for item in observations}
        assert spans.keys() == {item["id"] for item in trace["spans"]}
        assert all(item["traceId"] == trace_id for item in observations)
        assert all(
            spans[item["id"]]["parentObservationId"] == item["parent_id"]
            for item in trace["spans"]
        )
        (model_span,) = (item for item in observations if item["type"] == "GENERATION")
        assert model_span["inputUsage"] == trace["attributes"]["input_tokens"] > 0
        assert model_span["outputUsage"] == trace["attributes"]["output_tokens"] > 0
        assert model_span["totalCost"] == 0
        checked = cli("trace-check", trace_id)
        assert checked["found"] and checked["observations"] == len(observations)
        save("trace-check", checked)
        write = cli("trace-scores", answers, scores, "--wait-seconds", 45)
        assert write["posted"] == write["read_back"] == 1
        assert (
            write["missing_score"]
            == write["missing_trace"]
            == write["trace_unavailable"]
            == 0
        )
        assert write["scores"][0]["trace_id"] == trace_id
        save("trace-scores", write)
        save("observations", observations)

        assert cli("trace-scores", answers, scores, "--wait-seconds", 5) == write
        unavailable = save(
            "local-only-answer",
            {**run, "rows": [{**run["rows"][0], "trace_id": uuid4().hex}]},
        )
        unavailable_scores = save(
            "local-only-ragas",
            {
                **scored,
                "answer_run_sha256": sha256(unavailable.read_bytes()).hexdigest(),
            },
        )
        skipped = cli(
            "trace-scores", unavailable, unavailable_scores, "--wait-seconds", 0
        )
        assert skipped["trace_unavailable"] == 1
        assert skipped["posted"] == skipped["read_back"] == 0
    finally:
        backend.close()


def test_matched_benchmark_reuses_frozen_corpus_and_checks_tools(
    tmp_path, pinned_snapshot
):
    pytest.importorskip(
        "mcp", reason="install the benchmark extra for the full workflow"
    )
    from evaluation_driven_agentic_rag_system.evaluation.benchmark import (
        ARMS,
        run_benchmark,
    )

    qdrant = _asset("RAG_TEST_QDRANT_BINARY")
    model = _asset("RAG_TEST_MODEL_DIR")
    manifest = json.loads(pinned_snapshot.read_bytes())
    for split, query, anchor in (
        (
            "validation",
            "What value is used for the health endpoint?",
            "The Quartz readiness probe",
        ),
        ("test", "Describe the HTTP status check", "readiness probe uses GET"),
    ):
        record = {
            "id": split,
            "family": split,
            "query": query,
            "category": "exact",
            "expected": "answer",
            "review_status": "unreviewed",
            "reference": "GET /status.",
            "evidence": [{"source": "quartz.md", "anchor": anchor}],
        }
        rows = [record]
        if split == "test":
            rows.append(
                {
                    "id": "arithmetic",
                    "family": "arithmetic",
                    "query": "calculate 2 + 2",
                    "category": "tool",
                    "expected": "tool",
                    "review_status": "unreviewed",
                    "reference": "4",
                    "tool": {
                        "name": "calculate",
                        "arguments": {"expression": "2 + 2"},
                        "result": {"value": 4.0},
                    },
                }
            )
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["splits"][split]["sha256"] = sha256(path.read_bytes()).hexdigest()
    pinned_snapshot.write_text(json.dumps(manifest))
    dataset = load_dataset(pinned_snapshot)

    class Reranker:
        model_id = "fixture-reranker"

        def score(self, query, passages):
            return [1.0] * len(passages)

    output = tmp_path / "benchmark"
    with _serve(qdrant, tmp_path) as client:
        summary = run_benchmark(
            dataset,
            output,
            client,
            FastEmbedProvider(model),
            tmp_path,
            Reranker(),
            MockGenerator(),
            generation_identity={"revision": "fixture"},
            seed=19,
            repeats=1,
            cold_cases=0,
            reset_model=None,
            label_reviews=set(),
            guard_calibration={},
            chunk_grid=(ChunkConfig(),),
        )
    assert set(summary["warm"]) == set(ARMS)
    assert all(row["requests"] == 2 for row in summary["warm"].values())
    assert summary["primary_document_task_success"] is None
    assert (
        summary["paired_warm"]["F_minus_F_without_mcp"]["tool_result_correct"][
            "difference"
        ]
        == 1
    )
    assert set(summary["retrieval"]["summary"]) == {
        "bm25",
        "dense",
        "hybrid",
        "dense+rerank",
        "hybrid+rerank",
    }
    from evaluation_driven_agentic_rag_system.evaluation.observations import (
        load_answer_run,
    )

    _, digest, cases = load_answer_run(output / "answers-F.json", dataset)
    assert digest and set(cases) == {"test", "arithmetic"}
    assert (
        json.loads((output / "freeze.json").read_bytes())["validation_sha256"]
        == dataset.split_hashes[Split.VALIDATION]
    )
