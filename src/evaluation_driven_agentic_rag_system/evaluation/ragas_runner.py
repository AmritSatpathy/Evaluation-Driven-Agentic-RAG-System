"""Execute RAGAS Collections metrics against explicit evaluator endpoints."""

import asyncio
import os
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile
from math import isfinite
from pathlib import Path
from statistics import fmean
from urllib.parse import urlsplit

import httpx
from instructor import Mode
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

from ..retrieval.embeddings import FastEmbedProvider
from .dataset import Example, Expectation

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)
_CITATION = re.compile(r"\s*\[S\d+\]")


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    endpoint: str
    model: str
    revision: str
    timeout: float = 30.0
    seed: int = 42
    max_tokens: int = 512
    relevancy_strictness: int = 3

    def __post_init__(self) -> None:
        url = urlsplit(self.endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Evaluator requires an explicit HTTP(S) endpoint without credentials"
            )
        if (
            not self.model.strip()
            or not self.revision.strip()
            or not isfinite(self.timeout)
            or self.timeout <= 0
            or self.max_tokens < 1
            or self.relevancy_strictness < 1
        ):
            raise ValueError(
                "Evaluator model, revision and positive limits are required"
            )


class LocalEmbeddings(BaseRagasEmbedding):
    """Use the same pinned CPU encoder family for all compared RAGAS arms."""

    def __init__(self, provider: FastEmbedProvider) -> None:
        super().__init__()
        self.provider = provider

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.provider.embed_documents([text])[0]

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


def _metric_args(name: str, row: dict, case: Example) -> dict | None:
    answer = row["answer"]
    contexts = [c["text"] for c in row["contexts"]]
    text = _CITATION.sub("", answer).strip() if answer else ""
    if name == "answer_relevancy":
        return {"user_input": case.query, "response": text} if text else None
    if name == "factual_correctness":
        return {"response": text, "reference": case.reference} if text else None
    if not contexts:
        return None
    arguments = {"user_input": case.query, "retrieved_contexts": contexts}
    if name == "faithfulness":
        return {**arguments, "response": text} if text else None
    return {**arguments, "reference": case.reference}


def _failure(status: str, kind: str | None = None) -> dict:
    return {"status": status, "score": None, "error_type": kind}


async def _score(metric, kwargs: dict, timeout: float) -> dict:
    try:
        result = await asyncio.wait_for(metric.ascore(**kwargs), timeout=timeout)
        value = float(result.value)
    except TimeoutError:
        return _failure("timeout", "TimeoutError")
    except Exception as exc:  # noqa: BLE001 - isolate independent third-party metric failures
        return _failure("error", type(exc).__name__)
    if not isfinite(value):
        return _failure("non_finite")
    return {"status": "ok", "score": value, "error_type": None}


def _prompt_templates(metric) -> dict[str, dict[str, str]]:
    return {
        name: {
            "module": type(prompt).__module__,
            "module_sha256": sha256(
                Path(getfile(type(prompt))).read_bytes()
            ).hexdigest(),
        }
        for name, prompt in vars(metric).items()
        if name.endswith("prompt") and hasattr(prompt, "to_string")
    }


async def evaluate_ragas(
    run: dict,
    run_sha256: str,
    cases: dict[str, Example],
    config: EvaluatorConfig,
    provider: FastEmbedProvider,
    *,
    metric_names: tuple[str, ...] = METRIC_NAMES,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    if (
        not metric_names
        or len(set(metric_names)) != len(metric_names)
        or set(metric_names) - set(METRIC_NAMES)
    ):
        raise ValueError("Select distinct supported RAGAS metric names")
    # RAGAS reads this opt-out at tracking time. Evaluation data goes only to
    # the endpoint the operator configured.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    http = httpx.AsyncClient(
        timeout=config.timeout, trust_env=False, transport=transport
    )
    async with AsyncOpenAI(
        base_url=config.endpoint,
        api_key=os.getenv("RAG_EVALUATOR_API_KEY") or "local",
        timeout=config.timeout,
        max_retries=0,
        http_client=http,
    ) as api:
        llm = llm_factory(
            config.model,
            client=api,
            mode=Mode.JSON_SCHEMA,
            temperature=0,
            max_tokens=config.max_tokens,
            seed=config.seed,
            max_retries=1,
        )
        factories = {
            "faithfulness": lambda: Faithfulness(llm=llm),
            "answer_relevancy": lambda: AnswerRelevancy(
                llm=llm,
                embeddings=LocalEmbeddings(provider),
                strictness=config.relevancy_strictness,
            ),
            "context_precision": lambda: ContextPrecision(llm=llm),
            "context_recall": lambda: ContextRecall(llm=llm),
            "factual_correctness": lambda: FactualCorrectness(
                llm=llm, mode="f1", beta=1.0, atomicity="low", coverage="low"
            ),
        }
        metrics = {key: factories[key]() for key in metric_names}
        results = {}
        for row in run["rows"]:
            case = cases[row["id"]]
            scores = {}
            for key, metric in metrics.items():
                if case.expected != Expectation.ANSWER:
                    scores[key] = _failure("not_applicable")
                elif (arguments := _metric_args(key, row, case)) is None:
                    scores[key] = _failure("missing_input")
                else:
                    scores[key] = await _score(metric, arguments, config.timeout)
            results[case.id] = scores
    summary = {}
    for key in metrics:
        rows = [scores[key] for scores in results.values()]
        values = [row["score"] for row in rows if row["status"] == "ok"]
        eligible = sum(row["status"] != "not_applicable" for row in rows)
        summary[key] = {
            "mean": fmean(values) if values else None,
            "scored": len(values),
            "eligible": eligible,
            "missing": eligible - len(values),
            "coverage": len(values) / eligible if eligible else None,
        }
    return {
        "schema_version": 1,
        "kind": "ragas",
        "ragas_version": version("ragas"),
        "answer_run_sha256": run_sha256,
        "dataset_sha256": run["dataset_sha256"],
        "evaluator": {
            **asdict(config),
            "temperature": 0,
            "structured_output": "json_schema",
        },
        "embeddings": asdict(provider.spec),
        "metric_prompt_templates": {
            key: _prompt_templates(metric) for key, metric in metrics.items()
        },
        "metric_options": {
            "factual_correctness": {
                "mode": "f1",
                "beta": 1,
                "atomicity": "low",
                "coverage": "low",
            }
        },
        "summary": summary,
        "scores": results,
    }
