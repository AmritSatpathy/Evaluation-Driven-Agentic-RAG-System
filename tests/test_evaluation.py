import json
import shutil
from hashlib import sha256
from math import log2
from pathlib import Path

import pytest

from evaluation_driven_agentic_rag_system.evaluation.dataset import Split, load_dataset
from evaluation_driven_agentic_rag_system.evaluation.metrics import score_ranking
from evaluation_driven_agentic_rag_system.evaluation.observations import load_answer_run
from evaluation_driven_agentic_rag_system.evaluation.review import (
    compare_review,
    prepare_review,
)

DATASET = Path(__file__).parents[1] / "corpus/evaluation-v1/manifest.json"


def test_versioned_dataset_and_sample_order():
    dataset = load_dataset(DATASET)
    assert {split: len(dataset.select(split, seed=42)) for split in Split} == {
        Split.DEVELOPMENT: 40,
        Split.VALIDATION: 20,
        Split.TEST: 20,
    }
    assert sum(len(case.evidence) for case in dataset.examples) == 69
    assert (
        dataset.select(Split.DEVELOPMENT, seed=7, limit=4)
        == dataset.select(Split.DEVELOPMENT, seed=7)[:4]
    )
    assert dataset.select(Split.DEVELOPMENT, seed=7, limit=4) != dataset.select(
        Split.DEVELOPMENT, seed=8, limit=4
    )
    assert all(case.review_status == "unreviewed" for case in dataset.examples)


@pytest.fixture
def copied_dataset(tmp_path):
    shutil.copy(DATASET.parent.parent / "sources.json", tmp_path / "sources.json")
    return shutil.copytree(DATASET.parent, tmp_path / "evaluation") / "manifest.json"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("checksum", "checksum mismatch"),
        ("family", "Family spans splits"),
        ("duplicate", "Duplicate or empty"),
        ("near_duplicate", "Near-duplicate"),
        ("anchor", "Evidence anchor spans splits"),
    ],
)
def test_load_rejects_corruption_and_split_leakage(copied_dataset, change, error):
    manifest = json.loads(copied_dataset.read_bytes())
    files = manifest["splits"]
    test = copied_dataset.parent / files["test"]["file"]
    development = copied_dataset.parent / files["development"]["file"]
    first = json.loads(development.read_text().splitlines()[0])
    lines = test.read_text().splitlines()
    row = json.loads(lines[0])
    if change == "family":
        row["family"] = first["family"]
    elif change == "duplicate":
        row["query"] = first["query"].upper().rstrip("?") + "!"
    elif change == "near_duplicate":
        row["query"] = first["query"].rstrip("?") + " exactly?"
    elif change == "anchor":
        row["evidence"] = first["evidence"]
    lines[0] = json.dumps(row)
    test.write_text("\n".join(lines) + "\n")
    if change != "checksum":
        files["test"]["sha256"] = sha256(test.read_bytes()).hexdigest()
        copied_dataset.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        load_dataset(copied_dataset)


def test_rank_metrics_by_hand_with_overlapping_labels_and_repeated_hits():
    result = score_ranking(
        [("noise", ()), ("hit", ("a", "b")), ("hit", ()), ("overlap", ("a",))],
        {"a": 2, "b": 1},
        cutoff=3,
    )
    assert result.recall == 1 and result.hit and result.all_required
    assert result.reciprocal_rank == 0.5
    assert result.known_precision == pytest.approx(1 / 3)
    assert result.ndcg == pytest.approx((3 / log2(3)) / (3 + 1 / log2(3)))
    assert result.retrieved == 3 and result.ranks_with_known_evidence == 2


def test_fixed_cutoff_charges_missing_rank_slots_and_rejects_no_labels():
    result = score_ranking([("a", ("a",))], {"a": 1, "b": 1}, cutoff=3)
    assert result.recall == 0.5 and result.known_precision == pytest.approx(1 / 3)
    assert result.all_required is False
    no_hit = score_ranking([("noise", ("unknown",))], {"a": 1}, cutoff=2)
    assert no_hit.recall == no_hit.ndcg == no_hit.reciprocal_rank == 0
    with pytest.raises(ValueError, match="positive labels"):
        score_ranking([], {}, 3)


def test_blind_review_preserves_bindings_and_compares_only_paired_scores(tmp_path):
    dataset = load_dataset(DATASET)
    case = next(item for item in dataset.examples if item.reference and item.evidence)
    path = tmp_path / "answers.json"
    run = {
        "schema_version": 1,
        "kind": "answers",
        "split": case.split,
        "dataset_sha256": dataset.sha256,
        "split_sha256": dataset.split_hashes[case.split],
        "source_manifest_sha256": dataset.source_manifest_sha256,
        "generator": "secret-model-label",
        "rows": [
            {
                "id": case.id,
                "answer": "A plausible answer.",
                "contexts": [{"citation_id": "S1", "text": "Evidence."}],
            }
        ],
    }
    path.write_text(json.dumps(run))
    run, digest, cases = load_answer_run(path, dataset)
    packet = prepare_review(run, digest, cases, seed=4, limit=3)
    assert "secret-model-label" not in json.dumps(packet) and case.id not in json.dumps(
        packet
    )
    scores = {
        "schema_version": 1,
        "kind": "ragas",
        "answer_run_sha256": digest,
        "dataset_sha256": dataset.sha256,
        "scores": {
            case.id: {
                "faithfulness": {"score": 0.6},
                "factual_correctness": {"score": None},
            }
        },
    }
    with pytest.raises(ValueError, match="reviewer field"):
        compare_review(packet, run, digest, cases, scores)
    packet["reviewer"] = "unit-test fixture"
    packet["items"][0]["ratings"] = {"faithfulness": 0.5, "factual_correctness": 1}
    report = compare_review(packet, run, digest, cases, scores)
    assert report["summary"]["faithfulness"][
        "mean_absolute_difference"
    ] == pytest.approx(0.1)
    assert report["summary"]["factual_correctness"]["ratings"] == 1
    assert report["summary"]["factual_correctness"]["paired"] == 0
    packet["items"][0]["response"] = "wrong text"
    with pytest.raises(ValueError, match="does not match"):
        compare_review(packet, run, digest, cases, scores)


def test_answer_run_rejects_mismatched_dataset(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(
        json.dumps({"schema_version": 1, "kind": "answers", "split": "development"})
    )
    with pytest.raises(ValueError, match="frozen evaluation dataset"):
        load_answer_run(path, load_dataset(DATASET))
