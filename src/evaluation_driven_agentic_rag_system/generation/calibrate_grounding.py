"""Reproduce the guarded workflow's lexical threshold selection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .grounding import GROUNDING_VERSION, claim_support_score, relevance_score

GRID = (0.25, 0.4, 0.5, 0.6, 0.67, 0.75, 0.8, 1.0)


def calibrate(path: Path) -> dict:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    if fixture["schema_version"] != 1 or fixture["split"] != "validation":
        raise ValueError("Expected the version 1 validation fixture")
    results = {}
    for metric, score in (
        ("relevance", relevance_score),
        ("support", claim_support_score),
    ):
        cases = [
            {
                "id": case["id"],
                "positive": case["positive"],
                "score": score(case["text"], case["evidence"]),
            }
            for case in fixture["cases"]
            if case["metric"] == metric
        ]
        if {case["positive"] for case in cases} != {True, False}:
            raise ValueError(f"{metric} needs positive and negative cases")
        sweep = [
            {
                "threshold": threshold,
                "true_admits": sum(
                    case["positive"] and case["score"] >= threshold for case in cases
                ),
                "false_admits": sum(
                    not case["positive"] and case["score"] >= threshold
                    for case in cases
                ),
            }
            for threshold in GRID
        ]
        selected = next(
            (
                row["threshold"]
                for row in sweep
                if row["false_admits"] == 0 and row["true_admits"]
            ),
            None,
        )
        if selected is None:
            raise ValueError(f"No usable validation threshold for {metric}")
        results[metric] = {
            "selected_threshold": selected,
            "cases": cases,
            "sweep": sweep,
        }
    return {
        "policy": GROUNDING_VERSION,
        "split": "validation",
        "fixture_sha256": sha256(raw).hexdigest(),
        "selection": "Lowest grid threshold with zero false admits and at least one true admit",
        "metrics": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_file", type=Path)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.validation_file), indent=2))


if __name__ == "__main__":
    main()
