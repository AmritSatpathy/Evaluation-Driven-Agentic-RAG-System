"""Create one blind packet for the primary D versus E comparison."""

import json
from hashlib import sha256
from random import Random
from statistics import fmean

from .benchmark_metrics import mean, paired_interval
from .dataset import Expectation
from .review import _METRICS, _blind_id, prepare_review


def blind_packet(
    runs: dict, *, seed: int, reviewed: set[str] | None = None
) -> tuple[dict, dict[str, tuple[str, str]]]:
    packets = []
    binding = {}
    for arm in ("D", "E"):
        run, digest, cases = runs[arm]
        pool = [
            row
            for row in run["rows"]
            if (reviewed is None or row["id"] in reviewed)
            and cases[row["id"]].expected == Expectation.ANSWER
            and row["answer"]
            and row["contexts"]
        ]
        if pool:
            selected = {**run, "rows": pool}
            packets.append(
                prepare_review(selected, digest, cases, seed=seed, limit=len(pool))
            )
            binding.update(
                {_blind_id(digest, seed, row["id"]): (arm, row["id"]) for row in pool}
            )
    if not packets:
        return {
            "schema_version": 1,
            "reviewer": None,
            "seed": seed,
            "items": [],
        }, binding
    items = [item for packet in packets for item in packet["items"]]
    if len(items) != len(binding):
        raise ValueError("Blind answer IDs are ambiguous")
    Random(seed).shuffle(items)
    return {**packets[0], "items": items}, binding


def document_success(
    runs: dict, reviewed: set[str], packet: dict, *, seed: int
) -> dict:
    expected, binding = blind_packet(runs, seed=seed, reviewed=reviewed)
    lookup = {item["blind_id"]: item for item in expected["items"]}
    reviewer = packet.get("reviewer")
    if (
        (expected["items"] and (not isinstance(reviewer, str) or not reviewer.strip()))
        or packet.get("schema_version") != 1
        or packet.get("seed") != seed
    ):
        raise ValueError(
            "Enter the independent reviewer and preserve the packet provenance"
        )
    human = {}
    rating_rows = {}
    for item in packet["items"]:
        blind_id = item["blind_id"]
        original = lookup.pop(blind_id, None)
        if original is None or any(
            item.get(key) != original[key]
            for key in ("question", "response", "reference", "context")
        ):
            raise ValueError("Review item differs from the saved answer run")
        ratings = item["ratings"]
        if ratings.keys() != set(_METRICS) or any(
            value is not None
            and (type(value) not in (int, float) or value not in (0, 0.5, 1))
            for value in ratings.values()
        ):
            raise ValueError("Ratings must be 0, 0.5, 1, or null")
        human[binding[blind_id]] = (
            all(ratings[key] == 1 for key in _METRICS)
            if all(value is not None for value in ratings.values())
            else None
        )
        rating_rows[binding[blind_id]] = ratings
    if lookup:
        raise ValueError("Preserve every blind review item, including unrated answers")

    by_arm = {}
    for arm, (run, _, cases) in runs.items():
        scores = {}
        for row in run["rows"]:
            case = cases[row["id"]]
            if case.id not in reviewed or case.expected == Expectation.TOOL:
                continue
            value = row["expected_outcome_met"]
            if case.expected == Expectation.ANSWER and value:
                value = human.get((arm, case.id))
                if row["citation_validity"] != 1:
                    value = False
            scores[case.id] = {
                "family": case.family,
                "success": value,
                "answered": row["status"] == "answered",
            }
        by_arm[arm] = scores
    paired = paired_interval(by_arm["D"], by_arm["E"], "success", seed=seed)
    count = len(by_arm["D"])
    complete = count > 0 and paired["case_pairs"] == count
    selective = {}
    for arm, scores in by_arm.items():
        accepted = [key for key, row in scores.items() if row["answered"]]
        answered = mean(scores[key]["success"] for key in accepted)
        selective[arm] = {
            "answer_coverage": len(accepted) / count if count else None,
            "assessed_answers": answered["observed"],
            "risk": 1 - answered["mean"] if answered["mean"] is not None else None,
            "faithfulness": mean(
                rating_rows.get((arm, key), {}).get("faithfulness") for key in accepted
            ),
        }
    return {
        "answer_run_sha256": {arm: items[1] for arm, items in runs.items()},
        "reviewed_document_cases": count,
        "scored_pairs": paired["case_pairs"],
        "selective_performance": selective,
        "exploratory_partial_interval": paired
        if 0 < paired["case_pairs"] < count
        else None,
        "primary_E_minus_D": paired if complete else None,
        "primary_success_rates": {
            arm: fmean(row["success"] for row in scores.values())
            for arm, scores in by_arm.items()
        }
        if complete
        else None,
    }


def execute_review(args, dataset) -> dict:
    from .benchmark_cli import label_reviews
    from .observations import load_answer_run

    runs = {
        arm: load_answer_run(args.run_dir / f"answers-{arm}.json", dataset)
        for arm in ("D", "E")
    }
    d, e = runs["D"][0], runs["E"][0]
    fields = (
        "split",
        "corpus_fingerprint",
        "seed",
        "generation_revision",
        "embedding_model",
    )
    if (
        d["split"] != "test"
        or any(d[key] != e[key] for key in fields)
        or d["config"]["baseline"] != e["config"]["baseline"]
        or d["config"]["limits"] != e["config"]["limits"]
        or runs["D"][2].keys() != runs["E"][2].keys()
    ):
        raise ValueError("Blind comparison requires matched D and E test artifacts")
    reviewed = label_reviews(dataset, args.dataset, args.label_review)
    if args.ratings is None:
        return blind_packet(
            runs, seed=d["seed"], reviewed=reviewed if args.label_review else None
        )[0]
    raw = args.ratings.read_bytes()
    result = {
        "review_sha256": sha256(raw).hexdigest(),
        **document_success(runs, reviewed, json.loads(raw), seed=d["seed"]),
    }
    f, f_digest, f_cases = load_answer_run(args.run_dir / "answers-F.json", dataset)
    if (
        any(f[key] != e[key] for key in fields)
        or f["config"]["baseline"] != e["config"]["baseline"]
        or f["config"]["limits"] != e["config"]["limits"]
        or f_cases.keys() != runs["E"][2].keys()
    ):
        raise ValueError("Tool comparison requires matched E and F test artifacts")
    tool_ids = {key for key in reviewed if f_cases[key].expected == Expectation.TOOL}
    tool_arms = {}
    for name, run in (("E", e), ("F", f)):
        tool_arms[name] = {
            row["id"]: {"family": row["family"], "success": row["expected_outcome_met"]}
            for row in run["rows"]
            if row["id"] in tool_ids
        }
    result["tool_F_run_sha256"] = f_digest
    result["tool_F_minus_E"] = paired_interval(
        tool_arms["E"], tool_arms["F"], "success", seed=d["seed"]
    )
    result["tool_success_rates"] = {
        arm: mean(row["success"] for row in rows.values())
        for arm, rows in tool_arms.items()
    }
    if args.plot:
        from .benchmark_plots import write_review_plot

        summary = json.loads((args.run_dir / "summary.json").read_bytes())
        write_review_plot(result, summary, args.run_dir)
    return result
