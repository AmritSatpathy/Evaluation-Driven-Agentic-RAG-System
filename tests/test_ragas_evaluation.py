import asyncio
import json
from dataclasses import dataclass

import pytest

pytest.importorskip("ragas", reason="install the eval extra for RAGAS tests")

import httpx
from test_evaluation import DATASET

from evaluation_driven_agentic_rag_system.evaluation.dataset import (
    Expectation,
    load_dataset,
)
from evaluation_driven_agentic_rag_system.evaluation.ragas_runner import (
    METRIC_NAMES,
    EvaluatorConfig,
    _score,
    evaluate_ragas,
)


@dataclass(frozen=True)
class EmbeddingSpec:
    revision: str = "deterministic-fixture"


class EmbeddingFixture:
    spec = EmbeddingSpec()

    def embed_documents(self, documents):
        return [[1.0, 0.0] for _ in documents]


def test_real_collections_use_structured_evaluator_and_keep_missing_scores():
    data = load_dataset(DATASET)
    case = next(case for case in data.examples if case.expected == Expectation.ANSWER)
    skipped = next(
        case for case in data.examples if case.expected == Expectation.ABSTAIN
    )
    abstained = next(
        item
        for item in data.examples
        if item.expected == Expectation.ANSWER and item.id != case.id
    )
    run = {
        "dataset_sha256": data.sha256,
        "rows": [
            {
                "id": case.id,
                "answer": "The worker lease is 30 seconds. [S1]",
                "contexts": [{"text": "The worker lease is 30 seconds."}],
            },
            {"id": abstained.id, "answer": None, "contexts": []},
            {"id": skipped.id, "answer": None, "contexts": []},
        ],
    }
    calls = []

    def scripted(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.host == "fixture.test"
        assert payload["seed"] == 11
        assert "[S1]" not in payload["messages"][-1]["content"]
        name = payload["response_format"]["json_schema"]["name"]
        calls.append(name)
        response = {
            "StatementGeneratorOutput": {
                "statements": ["The worker lease is 30 seconds."]
            },
            "NLIStatementOutput": {
                "statements": [
                    {
                        "statement": "The lease is 30 seconds.",
                        "reason": "fixture",
                        "verdict": 1,
                    }
                ]
            },
            "AnswerRelevanceOutput": {"question": case.query, "noncommittal": 0},
            "ContextPrecisionOutput": {"reason": "fixture", "verdict": 1},
            "ContextRecallOutput": {
                "classifications": [
                    {
                        "statement": "The lease is 30 seconds.",
                        "reason": "fixture",
                        "attributed": 1,
                    }
                ]
            },
            "ClaimDecompositionOutput": {"claims": ["The lease is 30 seconds."]},
        }[name]
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "model": "fixture",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(response),
                        },
                    }
                ],
            },
        )

    scores = asyncio.run(
        evaluate_ragas(
            run,
            "answer-fixture",
            {item.id: item for item in (case, abstained, skipped)},
            EvaluatorConfig(
                "http://fixture.test/v1", "fixture", "test-version", seed=11
            ),
            EmbeddingFixture(),
            transport=httpx.MockTransport(scripted),
        )
    )
    assert len(set(calls)) == 6
    for metric in METRIC_NAMES:
        assert scores["scores"][case.id][metric]["score"] == pytest.approx(1)
        assert scores["scores"][abstained.id][metric]["status"] == "missing_input"
        assert scores["scores"][skipped.id][metric]["status"] == "not_applicable"
        assert scores["summary"][metric]["coverage"] == 0.5
        assert scores["metric_prompt_templates"][metric]


def test_metric_timeouts_errors_and_nan_produce_distinct_missing_scores():
    class Slow:
        async def ascore(self):
            await asyncio.sleep(0.1)

    class Bad:
        async def ascore(self):
            raise ValueError("synthetic private diagnostic")

    class Nan:
        @dataclass
        class Result:
            value: float = float("nan")

        async def ascore(self):
            return self.Result()

    assert asyncio.run(_score(Slow(), {}, 0.01))["status"] == "timeout"
    failure = asyncio.run(_score(Bad(), {}, 1))
    assert failure == {"status": "error", "score": None, "error_type": "ValueError"}
    assert asyncio.run(_score(Nan(), {}, 1)) == {
        "status": "non_finite",
        "score": None,
        "error_type": None,
    }
