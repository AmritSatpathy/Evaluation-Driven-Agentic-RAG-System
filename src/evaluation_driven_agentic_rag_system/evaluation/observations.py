"""Validate result provenance before grading or preparing a blind review."""

import json
from hashlib import sha256
from pathlib import Path

from .dataset import Dataset, Example, Split


def load_answer_run(
    path: Path, dataset: Dataset
) -> tuple[dict, str, dict[str, Example]]:
    raw = path.read_bytes()
    run = json.loads(raw)
    if run.get("schema_version") != 1 or run.get("kind") != "answers":
        raise ValueError("Expected a version 1 answer evaluation run")
    split = Split(run["split"])
    if (
        run.get("dataset_sha256") != dataset.sha256
        or run.get("split_sha256") != dataset.split_hashes[split]
        or run.get("source_manifest_sha256") != dataset.source_manifest_sha256
    ):
        raise ValueError("Answer results do not match the frozen evaluation dataset")
    eligible = {
        example.id: example for example in dataset.examples if example.split == split
    }
    matched = {}
    for row in run["rows"]:
        case_id = row["id"]
        if case_id not in eligible or case_id in matched:
            raise ValueError(f"Unexpected or duplicate result ID: {case_id}")
        matched[case_id] = eligible[case_id]
    if not matched:
        raise ValueError("Answer results contain no cases")
    return run, sha256(raw).hexdigest(), matched
