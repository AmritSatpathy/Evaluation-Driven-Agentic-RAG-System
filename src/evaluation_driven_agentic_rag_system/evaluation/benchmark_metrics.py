"""Summaries and paired intervals for the matched benchmark."""

from collections import Counter, defaultdict
from dataclasses import asdict
from random import Random
from statistics import fmean


def mean(values) -> dict:
    observed = [value for value in values if value is not None]
    return {"mean": fmean(observed) if observed else None, "observed": len(observed)}


def summarize(rows: list[dict]) -> dict:
    from ..retrieval.benchmark import SearchTimings

    counts = Counter(row["status"] for row in rows)
    latencies = [row["wall_ms"] for row in rows]
    duration = sum(latencies) / 1000
    labels = (
        "known_context_recall",
        "known_citation_recall",
        "citation_validity",
        "expected_outcome_met",
        "tool_selected",
        "tool_arguments_correct",
        "tool_result_correct",
        "guardrail_pass",
    )
    stages = defaultdict(list)
    for row in rows:
        for stage in row["stages"]:
            stages[stage["node"]].append(stage["duration_ms"])
    return {
        "requests": len(rows),
        "status_counts": dict(counts),
        "answer_coverage": counts["answered"] / len(rows),
        "latency": asdict(SearchTimings.summarize(latencies)),
        "serial_requests_per_second": len(rows) / duration if duration else None,
        "usage": {
            key: mean(row["usage"][key] for row in rows)
            for key in (
                "model_calls",
                "retrieval_calls",
                "tool_calls",
                "reported_input_tokens",
                "reported_output_tokens",
            )
        },
        "estimated_token_api_cost_usd": 0,
        "actual_api_charge_usd": None,
        "metrics": {key: mean(row[key] for row in rows) for key in labels},
        "stage_latency_ms": {
            key: {"mean": fmean(values), "calls": len(values)}
            for key, values in sorted(stages.items())
        },
    }


def paired_interval(
    control: dict[str, dict],
    intervention: dict[str, dict],
    metric: str,
    *,
    seed: int,
    resamples: int = 2000,
) -> dict:
    """Resample entire evidence families and retain all cases in a sampled family."""
    if control.keys() != intervention.keys() or resamples < 2:
        raise ValueError(
            "Paired intervals require matching case IDs and at least two resamples"
        )
    families: dict[str, list[float]] = defaultdict(list)
    for key in sorted(control):
        baseline, tested = control[key], intervention[key]
        if baseline["family"] != tested["family"]:
            raise ValueError("Paired family labels disagree")
        first, second = baseline[metric], tested[metric]
        if first is not None and second is not None:
            families[baseline["family"]].append(second - first)
    groups = list(families.values())
    deltas = [value for group in groups for value in group]
    interval = None
    if len(groups) > 1:
        rng = Random(seed)
        replicate = sorted(
            fmean(
                value for group in rng.choices(groups, k=len(groups)) for value in group
            )
            for _ in range(resamples)
        )
        interval = [
            replicate[int(0.025 * (resamples - 1))],
            replicate[int(0.975 * (resamples - 1))],
        ]
    return {
        "difference": fmean(deltas) if deltas else None,
        "interval_95": interval,
        "case_pairs": len(deltas),
        "families": len(groups),
    }


def compare(
    rows_by_arm: dict[str, list[dict]], pairs: tuple[tuple[str, str], ...], *, seed: int
) -> dict:
    metrics = (
        "known_context_recall",
        "expected_outcome_met",
        "tool_result_correct",
        "wall_ms",
    )

    def per_case(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[row["id"]].append(row)
        return {
            key: {
                "family": group[0]["family"],
                **{
                    metric: mean(row[metric] for row in group)["mean"]
                    for metric in metrics
                },
            }
            for key, group in groups.items()
        }

    indexed = {arm: per_case(rows) for arm, rows in rows_by_arm.items()}
    return {
        f"{intervention}_minus_{control}": {
            metric: paired_interval(
                indexed[control], indexed[intervention], metric, seed=seed
            )
            for metric in metrics
        }
        for control, intervention in pairs
    }
