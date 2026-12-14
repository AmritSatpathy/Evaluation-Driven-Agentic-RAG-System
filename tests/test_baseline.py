import json
from dataclasses import replace

import pytest

pytest.importorskip("qdrant_client", reason="install the rag extra for baseline tests")
pytest.importorskip("httpx", reason="install the rag extra for generation tests")

from evaluation_driven_agentic_rag_system.generation.baseline import (
    AnswerReason,
    AnswerStatus,
    BaselineConfig,
    BaselineRAG,
)
from evaluation_driven_agentic_rag_system.generation.prompt import (
    InvalidAnswer,
    build_prompt,
    parse_response,
)
from evaluation_driven_agentic_rag_system.generation.providers import (
    GenerationError,
    GenerationResult,
    MockGenerator,
)
from evaluation_driven_agentic_rag_system.ingestion.models import Chunk
from evaluation_driven_agentic_rag_system.observability.tracing import Telemetry
from evaluation_driven_agentic_rag_system.retrieval.hybrid import RetrievalHit
from evaluation_driven_agentic_rag_system.retrieval.rerank import (
    RerankerUnavailable,
    RerankStatus,
    ScoredEvidence,
    rerank_candidates,
)


def make_hit(key: str, text: str) -> RetrievalHit:
    chunk = Chunk(
        key,
        "doc",
        "doc",
        "fixture.md",
        "1",
        "Manual",
        text,
        20,
        20 + len(text),
        "Status",
        2,
        False,
    )
    return RetrievalHit(chunk, 0.5, "test", None, None)


class FixtureRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return list(self.hits)


class FixtureReranker:
    model_id = "test-cross-encoder"

    def __init__(self, result):
        self.result = result

    def score(self, query, passages):
        if isinstance(self.result, RerankerUnavailable):
            raise self.result
        return self.result


class StubGenerator:
    model_id = "test-generator"

    def __init__(self, text=None):
        self.text = text

    def generate(self, prompt, config):
        if self.text is None:
            raise GenerationError("synthetic HTTP failure", 2)
        return GenerationResult(self.text, self.model_id, 40, 8, "stop")


def test_reranking_reorders_candidates_and_preserves_ties():
    hits = [
        make_hit("first", "first"),
        make_hit("second", "second"),
        make_hit("third", "third"),
    ]
    result = rerank_candidates("query", hits, FixtureReranker([0.2, 2.0, 2.0]))
    assert result.status == RerankStatus.APPLIED
    assert [entry.retrieval_rank for entry in result.evidence] == [2, 3, 1]
    assert [entry.rerank_score for entry in result.evidence] == [2, 2, 0.2]
    assert result.latency_ms >= 0


@pytest.mark.parametrize("scores", [[], [float("nan")], RerankerUnavailable("offline")])
def test_reranker_falls_back_without_dropping_candidates(scores):
    hit = make_hit("first", "first")
    result = rerank_candidates("query", [hit], FixtureReranker(scores))
    assert result.status == RerankStatus.FALLBACK
    assert result.evidence == (ScoredEvidence(hit, 1),)
    assert result.failure


def test_prompt_utf8_cap_and_citation_offsets():
    text = 'An entry 火 with "quotes" and a newline.\n' * 40
    entry = ScoredEvidence(make_hit("first", text), 1)
    prompt = build_prompt("What is 火?", (entry,), max_bytes=680, max_chunks=1)
    assert len((prompt.system + prompt.user).encode()) == prompt.byte_count <= 680
    citation = prompt.evidence[0]
    assert 0 < len(citation.excerpt) < len(text)
    assert citation.excerpt == text[: citation.char_end - citation.char_start]
    assert citation.page == 2
    assert json.loads(prompt.user)["evidence"][0]["text"] == citation.excerpt


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"status":"answered","answer":"Test","citation_ids":["S99"]}',
        '{"status":"answered","answer":"Test [S2]","citation_ids":["S1"]}',
        '{"status":"answered","answer":"Test","citation_ids":[]}',
        '{"status":"insufficient_evidence","answer":"Test","citation_ids":[]}',
    ],
)
def test_invalid_citation_or_schema_abstains(raw):
    rag = BaselineRAG(
        FixtureRetriever([make_hit("first", "Actual text")]), StubGenerator(raw)
    )
    result = rag.answer("test?")
    assert (result.status, result.reason) == (
        AnswerStatus.ABSTAINED,
        AnswerReason.INVALID_MODEL_OUTPUT,
    )
    assert result.answer is None and result.citations == ()
    assert result.trace.input_tokens == 40


def test_baseline_context_reranking_and_source_provenance():
    retriever = FixtureRetriever(
        [make_hit("first", "Wrong context"), make_hit("second", "Correct evidence")]
    )
    rag = BaselineRAG(retriever, MockGenerator(), FixtureReranker([0, 1]))
    config = replace(BaselineConfig(), max_context_chunks=1)
    result = rag.answer("  What happened?  ", config=config)
    assert result.status == AnswerStatus.ANSWERED
    assert result.answer == "Correct evidence"
    assert result.citations[0].chunk_id == "second"
    assert result.citations[0].retrieval_rank == 2
    assert result.citations[0].source == "fixture.md"
    assert result.trace.candidates == 2 and result.trace.context_chunks == 1
    assert result.trace.rerank_status == RerankStatus.APPLIED
    assert retriever.calls[0][0] == "What happened?" and len(retriever.calls) == 1


def test_abstention_context_exhaustion_and_provider_error_are_distinct():
    hit = make_hit("test", "evidence")
    no_evidence = BaselineRAG(FixtureRetriever([]), StubGenerator()).answer("why?")
    assert (
        no_evidence.reason == AnswerReason.NO_EVIDENCE
        and no_evidence.trace.generation_attempts == 0
    )

    budget = build_prompt("why?", (), max_bytes=700, max_chunks=1).byte_count
    config = replace(BaselineConfig(), max_prompt_bytes=budget)
    no_context = BaselineRAG(FixtureRetriever([hit]), StubGenerator()).answer(
        "why?", config=config
    )
    assert no_context.reason == AnswerReason.CONTEXT_EXHAUSTED

    response = '{"status":"insufficient_evidence","answer":"","citation_ids":[]}'
    model_abstained = BaselineRAG(
        FixtureRetriever([hit]), StubGenerator(response)
    ).answer("why?")
    assert model_abstained.reason == AnswerReason.INSUFFICIENT_EVIDENCE
    failure = BaselineRAG(FixtureRetriever([hit]), StubGenerator()).answer("why?")
    assert (
        failure.status == AnswerStatus.ERROR and failure.trace.generation_attempts == 2
    )


def test_baseline_traces_reranker_fallback_and_failed_provider_attempts(tmp_path):
    log = tmp_path / "baseline.jsonl"
    pipeline = BaselineRAG(
        FixtureRetriever([make_hit("test", "PRIVATE_EVIDENCE")]),
        StubGenerator(),
        FixtureReranker(RerankerUnavailable("PRIVATE_FAILURE")),
        telemetry=Telemetry(log, remote_requested=True),
    )
    result = pipeline.answer("PRIVATE_QUERY?")
    assert result.reason == AnswerReason.GENERATION_FAILED
    raw = log.read_text()
    assert "PRIVATE" not in raw
    data = json.loads(raw)
    assert result.telemetry.trace_id == data["trace_id"]
    assert data["remote_status"] == "unconfigured"
    assert data["cost"]["estimated_api_cost_usd"] is None
    stages = {row["name"]: row["attributes"] for row in data["spans"]}
    assert stages["rerank"]["rerank_status"] == "fallback"
    assert stages["rerank"]["fallback"] == "reranker_unavailable"
    assert stages["model_call"]["attempts"] == 2
    assert "input_tokens" not in stages["model_call"]


def test_duplicate_citation_ids_resolve_once():
    prompt = build_prompt(
        "why?",
        (ScoredEvidence(make_hit("a", "Evidence"), 1),),
        max_bytes=700,
        max_chunks=1,
    )
    resolved = parse_response(
        '{"status":"answered","answer":"Test [S1]","citation_ids":["S1","S1"]}', prompt
    )
    assert len(resolved.citations) == 1
    with pytest.raises(InvalidAnswer):
        parse_response('{"status":"answered","answer":"x","reasons":[]}', prompt)
