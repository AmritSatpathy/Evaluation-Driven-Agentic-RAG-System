"""Prepare de-identified review packets and compare submitted human ratings."""

from collections import Counter
from hashlib import sha256
from random import Random
from statistics import fmean

from .dataset import Example, Expectation

_METRICS = ("faithfulness", "factual_correctness")


def _blind_id(run_sha256: str, seed: int, case_id: str) -> str:
    return sha256(f"{run_sha256}:{seed}:{case_id}".encode()).hexdigest()[:16]


def prepare_review(
    run: dict, run_sha256: str, cases: dict[str, Example], *, seed: int, limit: int
) -> dict:
    if limit < 1:
        raise ValueError("Review size must be positive")
    pool = [
        row
        for row in run["rows"]
        if cases[row["id"]].expected == Expectation.ANSWER
        and row["answer"]
        and row["contexts"]
    ]
    if not pool:
        raise ValueError("Blind semantic review needs answered document cases")
    rng = Random(seed)
    rng.shuffle(pool)
    seen: Counter = Counter()

    def category_position(row: dict) -> int:
        category = cases[row["id"]].category
        seen[category] += 1
        return seen[category]

    selected = sorted(pool, key=category_position)[:limit]
    rng.shuffle(selected)
    return {
        "schema_version": 1,
        "reviewer": None,
        "seed": seed,
        "instructions": {
            "faithfulness": "Score whether the response is supported by the displayed context.",
            "factual_correctness": "Score whether the response matches the factual content of the reference.",
            "scale": "Use 0 for unsupported or wrong, 0.5 for partly supported or correct, and 1 for fully supported or correct.",
        },
        "items": [
            {
                "blind_id": _blind_id(run_sha256, seed, row["id"]),
                "question": cases[row["id"]].query,
                "response": row["answer"],
                "reference": cases[row["id"]].reference,
                "context": [
                    {"citation_id": item["citation_id"], "text": item["text"]}
                    for item in row["contexts"]
                ],
                "ratings": dict.fromkeys(_METRICS),
                "notes": None,
            }
            for row in selected
        ],
    }


def _review_items(
    packet: dict, run: dict, run_sha256: str, cases: dict[str, Example]
) -> dict[str, dict]:
    if packet["schema_version"] != 1 or not packet["items"]:
        raise ValueError("Expected a nonempty version 1 blind review packet")
    lookup = {
        _blind_id(run_sha256, packet["seed"], row["id"]): row for row in run["rows"]
    }
    rows = {}
    for item in packet["items"]:
        row = lookup.get(item["blind_id"])
        if row is None or row["id"] in rows:
            raise ValueError("Unknown or duplicate blind review ID")
        key = row["id"]
        context = [
            {"citation_id": span["citation_id"], "text": span["text"]}
            for span in row["contexts"]
        ]
        if (
            item["question"] != cases[key].query
            or item["response"] != row["answer"]
            or item["reference"] != cases[key].reference
            or item["context"] != context
        ):
            raise ValueError(
                "Blind review text does not match the frozen answer and evidence"
            )
        rows[key] = item
    return rows


def review_ids(
    packet: dict, run: dict, run_sha256: str, cases: dict[str, Example]
) -> set[str]:
    return set(_review_items(packet, run, run_sha256, cases))


def compare_review(
    packet: dict, run: dict, run_sha256: str, cases: dict[str, Example], scores: dict
) -> dict:
    if (
        scores.get("schema_version") != 1
        or scores.get("kind") != "ragas"
        or scores["answer_run_sha256"] != run_sha256
        or scores["dataset_sha256"] != run["dataset_sha256"]
    ):
        raise ValueError(
            "Human ratings and RAGAS results must refer to the same frozen run"
        )
    reviewer = packet.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("The independent reviewer field is required")
    rows = {}
    for key, item in _review_items(packet, run, run_sha256, cases).items():
        ratings = item["ratings"]
        if ratings.keys() != set(_METRICS) or any(
            value is not None
            and (type(value) not in (int, float) or value not in (0, 0.5, 1))
            for value in ratings.values()
        ):
            raise ValueError("Review scores must be 0, 0.5, 1 or null for missing")
        rows[key] = {
            metric: {
                "human": ratings[metric],
                "ragas": scores["scores"].get(key, {}).get(metric, {}).get("score"),
            }
            for metric in _METRICS
        }
    if not any(
        pair["human"] is not None for row in rows.values() for pair in row.values()
    ):
        raise ValueError("No independent ratings were entered")
    summary = {}
    for metric in _METRICS:
        entries = [row[metric] for row in rows.values()]
        differences = [
            entry["ragas"] - entry["human"]
            for entry in entries
            if entry["ragas"] is not None and entry["human"] is not None
        ]
        summary[metric] = {
            "ratings": sum(entry["human"] is not None for entry in entries),
            "paired": len(differences),
            "mean_absolute_difference": fmean(map(abs, differences))
            if differences
            else None,
            "mean_ragas_minus_human": fmean(differences) if differences else None,
        }
    return {
        "answer_run_sha256": run_sha256,
        "reviewer": reviewer,
        "summary": summary,
        "rows": rows,
    }
