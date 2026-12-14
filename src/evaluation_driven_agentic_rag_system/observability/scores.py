"""Bind successfully scored RAGAS rows to their exact answer traces."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from .langfuse import valid_trace_id

_METRICS = frozenset(
    {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "factual_correctness",
    }
)


@dataclass(frozen=True, slots=True)
class ScoreBatch:
    scores: list[dict]
    missing_score: int
    missing_trace: int


def ragas_scores(answers_path: Path, scores_path: Path) -> ScoreBatch:
    raw_answers, raw_scores = answers_path.read_bytes(), scores_path.read_bytes()
    run, result = json.loads(raw_answers), json.loads(raw_scores)
    if (
        run.get("schema_version") != 1
        or run.get("kind") != "answers"
        or result.get("schema_version") != 1
        or result.get("kind") != "ragas"
        or result.get("answer_run_sha256") != sha256(raw_answers).hexdigest()
        or result.get("dataset_sha256") != run.get("dataset_sha256")
    ):
        raise ValueError("RAGAS scores must match the exact answer run")
    index = {row["id"]: row for row in run["rows"]}
    if len(index) != len(run["rows"]) or set(result["scores"]) - index.keys():
        raise ValueError("Evaluation results have unknown or duplicate answer IDs")
    digest = sha256(raw_scores).hexdigest()
    scores = []
    missing_score = missing_trace = 0
    for case_id, metrics in result["scores"].items():
        trace_id = index[case_id].get("trace_id")
        if trace_id is not None and not valid_trace_id(trace_id):
            raise ValueError("Invalid trace ID in the answer run")
        for metric, observation in metrics.items():
            if metric not in _METRICS:
                raise ValueError("Unknown RAGAS metric")
            value = observation["score"]
            if observation["status"] != "ok" and value is None:
                missing_score += 1
                continue
            if (
                observation["status"] != "ok"
                or type(value) not in (int, float)
                or not isfinite(value)
            ):
                raise ValueError("Invalid RAGAS score")
            if trace_id is None:
                missing_trace += 1
                continue
            scores.append(
                {
                    "id": str(
                        uuid5(NAMESPACE_URL, f"ragas:{digest}:{case_id}:{metric}")
                    ),
                    "traceId": trace_id,
                    "name": f"ragas.{metric}",
                    "value": value,
                    "dataType": "NUMERIC",
                    "timestamp": run["created_at"],
                }
            )
    return ScoreBatch(scores, missing_score, missing_trace)
