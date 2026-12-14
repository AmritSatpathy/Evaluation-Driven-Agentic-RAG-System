import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from evaluation_driven_agentic_rag_system.evaluation.benchmark_audit import (
    _match_schedule,
    execute,
)
from evaluation_driven_agentic_rag_system.evaluation.dataset import Split, load_dataset

ROOT = Path(__file__).parents[1]


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        dataset=ROOT / "corpus/evaluation-v1/manifest.json",
        report=ROOT / "report/m12-benchmark-pilot.json",
        freeze=ROOT / "report/m12-pilot-freeze.json",
        lock=ROOT / "uv.lock",
        guard_fixture=ROOT / "corpus/grounding-validation-v1.json",
        run_dir=None,
        label_review=None,
        ratings=None,
    )


def test_audit_published_provenance_without_private_artifacts():
    args = _args()
    result = execute(args, load_dataset(args.dataset))
    assert result == {
        "public_evidence": {
            "validation_settings": 16,
            "test_cases": 20,
            "arms": 9,
            "warm_requests": 360,
            "model_reset_requests": 9,
        },
        "raw_evidence": None,
    }


def test_audit_rejects_modified_freeze_and_selection_even_with_updated_hash(tmp_path):
    args = _args()
    report = json.loads(args.report.read_bytes())
    freeze = json.loads(args.freeze.read_bytes())
    freeze["context_chunks"] = 1
    args.freeze = tmp_path / "modified-freeze.json"
    args.freeze.write_text(json.dumps(freeze))
    dataset = load_dataset(args.dataset)
    with pytest.raises(ValueError, match="SHA-256"):
        execute(args, dataset)
    report["source"]["benchmark_freeze_sha256"] = sha256(
        args.freeze.read_bytes()
    ).hexdigest()
    args.report = tmp_path / "modified-report.json"
    args.report.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="selected context cap"):
        execute(args, dataset)


def test_audit_rejects_incomplete_or_reordered_paired_requests():
    args = _args()
    dataset = load_dataset(args.dataset)
    freeze = json.loads(args.freeze.read_bytes())
    cases = dataset.select(Split.TEST, seed=freeze["seed"])
    arms = tuple(freeze["arms"])
    rng = Random(freeze["seed"])

    def row(phase, repeat, arm, case):
        return {
            "phase": phase,
            "repeat": repeat,
            "arm": arm,
            "id": case.id,
            "category": case.category,
            "family": case.family,
            "expected": case.expected,
        }

    rows = [
        row("model_cold", 0, arm, case)
        for case in cases[: freeze["model_cold_cases_per_arm"]]
        for arm in rng.sample(arms, len(arms))
    ]
    for repeat in range(freeze["warm_repeats"]):
        for case in rng.sample(cases, len(cases)):
            rows.extend(
                row("warm", repeat, arm, case) for arm in rng.sample(arms, len(arms))
            )
    assert all(
        len(group) == 40 for group in _match_schedule(dataset, freeze, rows).values()
    )
    with pytest.raises(ValueError, match="paired request schedule"):
        _match_schedule(dataset, freeze, rows[:-1])
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="paired request schedule"):
        _match_schedule(dataset, freeze, rows)
