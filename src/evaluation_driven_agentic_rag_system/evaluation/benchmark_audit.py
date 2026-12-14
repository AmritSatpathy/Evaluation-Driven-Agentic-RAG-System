"""Verify the frozen pilot's provenance and recompute its reported results."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

from ..generation.calibrate_grounding import calibrate
from .dataset import Dataset, Split

COMMAND = "audit-benchmark"


def add_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        COMMAND, help="Verify a frozen benchmark report and optional raw evidence"
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("report/m12-benchmark-pilot.json")
    )
    parser.add_argument(
        "--freeze", type=Path, default=Path("report/m12-pilot-freeze.json")
    )
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    parser.add_argument(
        "--guard-fixture",
        type=Path,
        default=Path("corpus/grounding-validation-v1.json"),
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--label-review", type=Path)
    parser.add_argument("--ratings", type=Path)


def _same(field: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"Benchmark audit mismatch for {field}")


def _json(path: Path, digest: str | None = None) -> dict:
    raw = path.read_bytes()
    if digest is not None:
        _same(f"SHA-256 of {path.name}", sha256(raw).hexdigest(), digest)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return value


def _validate_public(
    dataset: Dataset, report: dict, freeze: dict, *, lock: Path, guard_fixture: Path
) -> dict:
    source = report["source"]
    for field, expected in (
        ("dataset_manifest_sha256", dataset.sha256),
        ("source_manifest_sha256", dataset.source_manifest_sha256),
        ("test_split_sha256", dataset.split_hashes[Split.TEST]),
        ("uv_lock_sha256", sha256(lock.read_bytes()).hexdigest()),
    ):
        _same(field, source[field], expected)
    _same("freeze dataset", freeze["dataset_sha256"], dataset.sha256)
    _same(
        "freeze validation split",
        freeze["validation_sha256"],
        dataset.split_hashes[Split.VALIDATION],
    )
    calibrated = calibrate(guard_fixture)
    _same("guard calibration", freeze["guard_calibration"], calibrated)
    _same(
        "guard policy",
        freeze["guard_policy"],
        {
            "version": calibrated["policy"],
            "relevance_min": calibrated["metrics"]["relevance"]["selected_threshold"],
            "support_min": calibrated["metrics"]["support"]["selected_threshold"],
        },
    )

    validation_count = sum(
        case.split == Split.VALIDATION and bool(case.evidence)
        for case in dataset.examples
    )
    grid = freeze["validation_grid"]
    if not grid or any(row["cases"] != validation_count for row in grid):
        raise ValueError(
            "Every validation candidate must cover the same labelled cases"
        )
    winner = max(
        grid,
        key=lambda row: (
            row["mean_known_context_recall"],
            -row["context_chunks"],
            -row["shortlist"],
        ),
    )
    _same("selected chunking", freeze["chunking"], winner["chunking"])
    _same("selected shortlist", freeze["retrieval"]["limit"], winner["shortlist"])
    _same("selected context cap", freeze["context_chunks"], winner["context_chunks"])
    _same(
        "selected corpus fingerprint", source["corpus_sha256"], winner["corpus_sha256"]
    )
    _same(
        "reported validation selection",
        report["validation"],
        {
            "candidates": len(grid),
            "selected_chunking": winner["chunking"],
            "retrieval": freeze["retrieval"],
            "context_chunks": winner["context_chunks"],
            "known_context_recall": winner["mean_known_context_recall"],
        },
    )

    arms = freeze["arms"]
    if not set("ABCDEF") <= arms.keys():
        raise ValueError("The frozen benchmark is missing an A–F arm")
    _same("reported arm IDs", arms.keys(), report["warm_all_cases"].keys())
    reference = arms["D"]["workflow"]
    for name, arm in arms.items():
        workflow = arm["workflow"]
        baseline = workflow["baseline"]
        control = reference["baseline"]
        _same(
            f"{name} generation controls", baseline["generation"], control["generation"]
        )
        _same(f"{name} retrieval controls", baseline["retrieval"], freeze["retrieval"])
        _same(
            f"{name} evidence cap",
            baseline["max_context_chunks"],
            freeze["context_chunks"],
        )
        _same(
            f"{name} prompt byte limit",
            baseline["max_prompt_bytes"],
            control["max_prompt_bytes"],
        )
        _same(f"{name} resource ceilings", workflow["limits"], reference["limits"])

    workload = report["test_workload"]
    cases = dataset.select(Split.TEST, seed=freeze["seed"])
    _same("seed", workload["seed"], freeze["seed"])
    _same("test case count", workload["cases"], len(cases))
    _same(
        "test category counts",
        workload["by_category"],
        Counter(case.category for case in cases),
    )
    _same("warm repeats", workload["warm_repeats"], freeze["warm_repeats"])
    _same(
        "warm requests",
        workload["warm_total"],
        len(cases) * len(arms) * freeze["warm_repeats"],
    )
    _same(
        "model-reset requests",
        workload["model_reset_total"],
        len(arms) * freeze["model_cold_cases_per_arm"],
    )
    _same(
        "reported warm requests",
        sum(arm["requests"] for arm in report["warm_all_cases"].values()),
        workload["warm_total"],
    )
    _same(
        "reported model-reset requests",
        sum(arm["requests"] for arm in report["model_reset"].values()),
        workload["model_reset_total"],
    )
    _same(
        "review decisions",
        report["label_review"]["approved"] + report["label_review"]["rejected"],
        len(cases),
    )
    return {
        "validation_settings": len(grid),
        "test_cases": len(cases),
        "arms": len(arms),
        "warm_requests": workload["warm_total"],
        "model_reset_requests": workload["model_reset_total"],
    }


def _match_schedule(
    dataset: Dataset, freeze: dict, rows: list[dict]
) -> dict[str, list[dict]]:
    cases = dataset.select(Split.TEST, seed=freeze["seed"])
    by_id = {case.id: case for case in cases}
    arms = tuple(freeze["arms"])
    rng = Random(freeze["seed"])
    schedule = [
        ("model_cold", 0, arm, case.id)
        for case in cases[: freeze["model_cold_cases_per_arm"]]
        for arm in rng.sample(arms, len(arms))
    ]
    schedule += [
        ("warm", repeat, arm, case.id)
        for repeat in range(freeze["warm_repeats"])
        for case in rng.sample(cases, len(cases))
        for arm in rng.sample(arms, len(arms))
    ]
    _same(
        "paired request schedule",
        [(row["phase"], row["repeat"], row["arm"], row["id"]) for row in rows],
        schedule,
    )
    warm = {arm: [] for arm in arms}
    for row in rows:
        case = by_id[row["id"]]
        _same(
            "request category, family and expectation",
            (row["category"], row["family"], row["expected"]),
            (case.category, case.family, case.expected),
        )
        if row["phase"] == "warm":
            warm[row["arm"]].append(row)
    return warm


def _reproduce(
    args: argparse.Namespace, dataset: Dataset, report: dict, freeze: dict
) -> dict:
    from .benchmark import PAIRS
    from .benchmark_metrics import compare, summarize
    from .benchmark_review import execute_review
    from .observations import load_answer_run

    root = args.run_dir
    source = report["source"]
    _json(root / "freeze.json", source["benchmark_freeze_sha256"])
    summary = _json(root / "summary.json", source["full_results_sha256"])
    rows = _json(root / "requests.json", source["requests_sha256"])["rows"]
    _same("summary freeze", summary["freeze_sha256"], source["benchmark_freeze_sha256"])
    _same("summary corpus", summary["corpus_fingerprint"], source["corpus_sha256"])
    warm = _match_schedule(dataset, freeze, rows)
    computed = {arm: summarize(group) for arm, group in warm.items()}
    _same("warm summaries", computed, report["warm_all_cases"])
    _same("raw summary warm metrics", computed, summary["warm"])
    cold = {
        arm: summarize(group)
        for arm in warm
        if (
            group := [
                row
                for row in rows
                if row["arm"] == arm and row["phase"] == "model_cold"
            ]
        )
    }
    _same("model-reset summaries", cold, report["model_reset"])
    _same(
        "paired family intervals",
        compare(warm, PAIRS, seed=freeze["seed"]),
        report["paired_proxy_metrics"],
    )
    retrieval = _json(root / "retrieval.json")
    _same(
        "retrieval summaries",
        {key: retrieval[key] for key in report["retrieval"]},
        report["retrieval"],
    )

    digests = {}
    for arm, group in warm.items():
        run, digest, _ = load_answer_run(root / f"answers-{arm}.json", dataset)
        first_trial = sorted(
            (row for row in group if row["repeat"] == 0), key=lambda row: row["id"]
        )
        _same(f"{arm} exact first-trial rows", run["rows"], first_trial)
        _same(
            f"{arm} exact frozen controls",
            run["config"],
            freeze["arms"][arm]["workflow"],
        )
        digests[arm] = digest
    for arm, diagnostic in report["ragas_diagnostic"].items():
        scores = _json(root / f"ragas-diagnostic-{arm}.json")
        _same(f"{arm} RAGAS run", scores["answer_run_sha256"], digests[arm])
        _same(f"{arm} RAGAS coverage", scores["summary"], diagnostic["score_coverage"])

    result = {
        "answer_artifacts": len(digests),
        "ragas_diagnostics": len(report["ragas_diagnostic"]),
    }
    if args.label_review is not None:
        _same(
            "label review SHA-256",
            sha256(args.label_review.read_bytes()).hexdigest(),
            report["label_review"]["label_review_sha256"],
        )
        reviewed = execute_review(
            argparse.Namespace(
                dataset=args.dataset,
                run_dir=root,
                label_review=args.label_review,
                ratings=args.ratings,
                plot=False,
            ),
            dataset,
        )
        _same(
            "reviewed document and tool comparisons",
            reviewed,
            report["reviewed_primary_document_comparison"],
        )
        result["reviewed_document_pairs"] = reviewed["scored_pairs"]
        result["reviewed_tool_pairs"] = reviewed["tool_F_minus_E"]["case_pairs"]
    return result


def execute(args: argparse.Namespace, dataset: Dataset) -> dict:
    if (args.label_review is None) != (args.ratings is None) or (
        args.label_review is not None and args.run_dir is None
    ):
        raise ValueError(
            "Supply the run directory, label review, and ratings together for independent review verification"
        )
    report = _json(args.report)
    freeze = _json(args.freeze, report["source"]["benchmark_freeze_sha256"])
    checked = _validate_public(
        dataset, report, freeze, lock=args.lock, guard_fixture=args.guard_fixture
    )
    return {
        "public_evidence": checked,
        "raw_evidence": _reproduce(args, dataset, report, freeze)
        if args.run_dir
        else None,
    }
