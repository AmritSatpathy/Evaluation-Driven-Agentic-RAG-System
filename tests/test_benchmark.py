import json
from pathlib import Path

import pytest

from evaluation_driven_agentic_rag_system.evaluation.benchmark_cli import label_reviews
from evaluation_driven_agentic_rag_system.evaluation.benchmark_metrics import (
    paired_interval,
)
from evaluation_driven_agentic_rag_system.evaluation.benchmark_review import (
    blind_packet,
    document_success,
)
from evaluation_driven_agentic_rag_system.evaluation.dataset import (
    Expectation,
    Split,
    load_dataset,
)

MANIFEST = Path(__file__).parents[1] / "corpus/evaluation-v1/manifest.json"


def test_paired_cluster_interval_retains_families_and_missing_values():
    def row(family, value):
        return {"family": family, "score": value}

    a = {"1": row("f1", 0), "2": row("f1", 0), "3": row("f2", 1), "4": row("f3", None)}
    b = {"1": row("f1", 1), "2": row("f1", 1), "3": row("f2", 0), "4": row("f3", 1)}
    result = paired_interval(a, b, "score", seed=42)
    assert result == {
        "difference": pytest.approx(1 / 3),
        "interval_95": [-1.0, 1.0],
        "case_pairs": 3,
        "families": 2,
    }
    assert result == paired_interval(a, b, "score", seed=42)
    with pytest.raises(ValueError, match="matching case IDs"):
        paired_interval(a, {"1": b["1"]}, "score", seed=42)
    assert (
        paired_interval({"1": a["1"]}, {"1": b["1"]}, "score", seed=42)["interval_95"]
        is None
    )


def test_label_review_is_bound_to_exact_frozen_questions(tmp_path):
    dataset = load_dataset(MANIFEST)
    assert label_reviews(dataset, MANIFEST, None) == set()
    rows = [
        json.loads(line)
        for line in MANIFEST.with_name("test.jsonl").read_text().splitlines()
    ]
    packet = {
        "schema_version": 1,
        "kind": "heldout_label_review",
        "reviewer": "fixture",
        "dataset_sha256": dataset.sha256,
        "split_sha256": dataset.split_hashes[Split.TEST],
        "cases": [{**row, "decision": "approve"} for row in rows],
    }
    review = tmp_path / "review.json"
    review.write_text(json.dumps(packet))
    assert label_reviews(dataset, MANIFEST, review) == {row["id"] for row in rows}
    packet["cases"][0]["query"] += " changed"
    review.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="match the frozen"):
        label_reviews(dataset, MANIFEST, review)


def test_primary_success_requires_complete_independent_pairs():
    dataset = load_dataset(MANIFEST)
    case = next(
        c
        for c in dataset.select(Split.TEST, seed=42)
        if c.expected == Expectation.ANSWER
    )

    def run(arm):
        return (
            {
                "rows": [
                    {
                        "id": case.id,
                        "answer": f"Response {arm}",
                        "contexts": [
                            {"citation_id": "S1", "text": "A fitted evidence excerpt."}
                        ],
                        "expected_outcome_met": True,
                        "status": "answered",
                        "citation_validity": 1.0,
                    }
                ]
            },
            arm * 64,
            {case.id: case},
        )

    runs = {"D": run("D"), "E": run("E")}
    packet, _ = blind_packet(runs, seed=42)
    assert len(packet["items"]) == 2
    packet["reviewer"] = "fixture"
    packet["items"][0]["ratings"] = {"faithfulness": 1, "factual_correctness": 1}
    assert (
        document_success(runs, {case.id}, packet, seed=42)["primary_E_minus_D"] is None
    )
    for item in packet["items"]:
        item["ratings"] = {
            "faithfulness": 1,
            "factual_correctness": int(item["response"] == "Response E"),
        }
    score = document_success(runs, {case.id}, packet, seed=42)
    assert score["scored_pairs"] == 1
    assert score["primary_E_minus_D"]["difference"] == 1
    packet["items"][0]["response"] = "substituted"
    with pytest.raises(ValueError, match="differs"):
        document_success(runs, {case.id}, packet, seed=42)


def test_empty_packet_scores_a_fully_abstaining_arm_without_human_ratings():
    dataset = load_dataset(MANIFEST)
    case = next(
        c
        for c in dataset.select(Split.TEST, seed=42)
        if c.expected == Expectation.ANSWER
    )
    row = {
        "id": case.id,
        "answer": None,
        "contexts": [],
        "expected_outcome_met": False,
        "status": "abstained",
    }
    runs = {arm: ({"rows": [row]}, arm * 64, {case.id: case}) for arm in ("D", "E")}
    packet, _ = blind_packet(runs, seed=42)
    result = document_success(runs, {case.id}, packet, seed=42)
    assert not packet["items"]
    assert result["scored_pairs"] == 1
    assert result["primary_success_rates"] == {"D": 0.0, "E": 0.0}
    assert result["selective_performance"]["E"]["risk"] is None
