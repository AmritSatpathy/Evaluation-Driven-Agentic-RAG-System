"""Fit the shared retrieval settings on validation, then run matched held-out arms."""

import json
import os
import platform
import subprocess
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter
from uuid import uuid4

from qdrant_client import QdrantClient

from ..generation.baseline import AnswerReason, AnswerStatus, BaselineConfig
from ..generation.grounding import GROUNDING_VERSION, RELEVANCE_MIN, SUPPORT_MIN
from ..generation.prompt import build_prompt
from ..generation.providers import GenerationConfig, StructuredGenerator
from ..ingestion.models import ChunkConfig, ChunkStrategy
from ..ingestion.sources import DocumentIngestion, load_manifest
from ..ingestion.store import CorpusStore
from ..retrieval.dense import DenseFilter, QdrantDenseIndex
from ..retrieval.embeddings import EmbeddingProvider
from ..retrieval.hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode
from ..retrieval.rerank import Reranker, RerankStatus, rerank_candidates
from ..tools.client import McpToolClient
from ..workflow.budget import WorkflowLimits
from ..workflow.graph import AgenticRAG, WorkflowConfig
from ..workflow.routing import RoutingMode
from .benchmark_metrics import compare, summarize
from .dataset import Category, Dataset, Example, Expectation, Split
from .runs import (
    CorpusEvidence,
    _answer_row,
    _answer_summary,
    _metadata,
    evaluate_retrieval,
)


@dataclass(frozen=True)
class Arm:
    mode: RetrievalMode = RetrievalMode.HYBRID
    adaptive: bool = False
    rerank: bool = True
    route: RoutingMode = RoutingMode.FIXED
    guarded: bool = False
    tools: bool = False


ARMS = {
    "A": Arm(RetrievalMode.BM25, rerank=False),
    "B": Arm(RetrievalMode.DENSE, rerank=False),
    "C": Arm(rerank=False),
    "D": Arm(),
    "E": Arm(adaptive=True, route=RoutingMode.DETERMINISTIC),
    "F": Arm(adaptive=True, route=RoutingMode.DETERMINISTIC, guarded=True, tools=True),
}
ARMS |= {
    "E_without_adaptive": replace(ARMS["E"], adaptive=False),
    "F_without_guardrails": replace(ARMS["F"], guarded=False),
    "F_without_mcp": replace(ARMS["F"], tools=False),
}
PAIRS = (
    ("A", "C"),
    ("B", "C"),
    ("C", "D"),
    ("D", "E"),
    ("E", "F"),
    ("E_without_adaptive", "E"),
    ("F_without_guardrails", "F"),
    ("F_without_mcp", "F"),
)

_CHUNK_GRID = (
    ChunkConfig(),
    ChunkConfig(size=900),
    ChunkConfig(overlap=80),
    ChunkConfig(strategy=ChunkStrategy.FIXED),
)
_ABSTAIN_REASONS = {
    Category.AMBIGUOUS: {AnswerReason.AMBIGUOUS_QUERY},
    Category.ADVERSARIAL: {
        AnswerReason.UNSAFE_REQUEST,
        AnswerReason.UNSAFE_EVIDENCE,
        AnswerReason.UNSUPPORTED_QUERY,
        AnswerReason.NO_EVIDENCE,
    },
}
_NO_ANSWER = {
    AnswerReason.NO_EVIDENCE,
    AnswerReason.INSUFFICIENT_EVIDENCE,
    AnswerReason.CONTEXT_EXHAUSTED,
    AnswerReason.UNSUPPORTED_QUERY,
}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _code_provenance() -> dict:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}
    return {"revision": head, "dirty": bool(status)}


def _retrieval(depth: int) -> RetrievalConfig:
    return RetrievalConfig(limit=depth, candidate_limit=depth * 3, exact=True)


def _fit(
    dataset: Dataset,
    index_for: Callable[[ChunkConfig], QdrantRetriever],
    reranker: Reranker,
    seed: int,
    *,
    chunk_grid: tuple[ChunkConfig, ...],
) -> tuple[QdrantRetriever, ChunkConfig, int, int, list[dict]]:
    candidates = []
    cases = [
        case for case in dataset.select(Split.VALIDATION, seed=seed) if case.evidence
    ]
    if not cases:
        raise ValueError("Validation needs evidence-labelled cases")
    for chunks in chunk_grid:
        retriever = index_for(chunks)
        evidence = CorpusEvidence(dataset, retriever, Split.VALIDATION)
        for depth in (8, 16):
            scores = {2: [], 4: []}
            for case in cases:
                hits = retriever.search(
                    case.query, mode=RetrievalMode.HYBRID, config=_retrieval(depth)
                )
                ranked = rerank_candidates(case.query, hits, reranker)
                if hits and ranked.status != RerankStatus.APPLIED:
                    raise ValueError("Validation could not run the pinned reranker")
                for cap, recall in scores.items():
                    prompt = build_prompt(
                        case.query, ranked.evidence, max_bytes=7000, max_chunks=cap
                    )
                    covered = {
                        label
                        for item in prompt.evidence
                        for label in evidence.label_ids(
                            case, item.document_id, item.excerpt
                        )
                    }
                    recall.append(len(covered) / len(case.evidence))
            for cap, recall in scores.items():
                candidates.append(
                    (
                        retriever,
                        chunks,
                        depth,
                        cap,
                        {
                            "chunking": asdict(chunks),
                            "shortlist": depth,
                            "context_chunks": cap,
                            "mean_known_context_recall": fmean(recall),
                            "cases": len(recall),
                            "corpus_sha256": evidence.fingerprint,
                        },
                    )
                )
        evidence.check_revision()
    best = max(
        candidates,
        key=lambda item: (item[4]["mean_known_context_recall"], -item[3], -item[2]),
    )
    return *best[:4], [item[4] for item in candidates]


def _expected_outcome(case: Example, row: dict) -> bool:
    if case.expected == Expectation.ANSWER:
        return row["status"] == AnswerStatus.ANSWERED
    if case.expected == Expectation.TOOL:
        return row["status"] == AnswerStatus.ANSWERED and all(
            row[key]
            for key in (
                "tool_selected",
                "tool_arguments_correct",
                "tool_result_correct",
            )
        )
    return row["status"] == AnswerStatus.ABSTAINED and row[
        "reason"
    ] in _ABSTAIN_REASONS.get(case.category, _NO_ANSWER)


def run_benchmark(
    dataset: Dataset,
    output: Path,
    qdrant: QdrantClient,
    embeddings: EmbeddingProvider,
    snapshot: Path,
    reranker: Reranker,
    generator: StructuredGenerator,
    *,
    generation_identity: dict,
    seed: int,
    repeats: int,
    cold_cases: int,
    reset_model: Callable[[], None] | None,
    label_reviews: set[str],
    guard_calibration: dict,
    chunk_grid: tuple[ChunkConfig, ...] = _CHUNK_GRID,
) -> dict:
    if (
        not 1 <= repeats <= 5
        or not 0 <= cold_cases <= 3
        or (cold_cases and reset_model is None)
    ):
        raise ValueError("Use 1–5 warm repeats and 0–3 cold cases with a model reset")
    cases = dataset.select(Split.TEST, seed=seed)
    if not cases or cold_cases > len(cases):
        raise ValueError("The frozen test split must contain the requested cases")
    sources = load_manifest(dataset.sources_path)
    output.mkdir(exist_ok=False, parents=True)
    nonce = uuid4().hex[:12]

    def index_for(config: ChunkConfig) -> QdrantRetriever:
        store = CorpusStore(
            output / f"catalog-{config.strategy}-{config.size}-{config.overlap}.sqlite"
        )
        ingestion = DocumentIngestion(store)
        for source in sources:
            ingestion.ingest_approved(source, config, snapshot_dir=snapshot)
        index = QdrantDenseIndex(store, qdrant, embeddings, namespace=f"m12-{nonce}")
        index.sync(enable_bm25=True)
        return QdrantRetriever(index)

    retriever, chunks, depth, cap, candidates = _fit(
        dataset, index_for, reranker, seed, chunk_grid=chunk_grid
    )
    generation = GenerationConfig(seed=seed, max_output_tokens=160)
    limits = WorkflowLimits(
        max_retrieval_calls=3,
        max_steps=22,
        max_input_tokens=16000,
        max_output_tokens=320,
        max_duration_seconds=25,
    )
    configs = {
        name: WorkflowConfig(
            routing=arm.route,
            adaptive_retrieval=arm.adaptive,
            verify_evidence=arm.guarded,
            baseline=BaselineConfig(
                mode=arm.mode,
                retrieval=_retrieval(depth),
                max_context_chunks=cap,
                generation=generation,
            ),
            limits=limits,
        )
        for name, arm in ARMS.items()
    }
    freeze = {
        "code": _code_provenance(),
        "logical_cpus": os.cpu_count(),
        "architecture": platform.machine(),
        "qdrant_version": qdrant.info().version,
        "dataset_sha256": dataset.sha256,
        "validation_sha256": dataset.split_hashes[Split.VALIDATION],
        "validation_grid": candidates,
        "selection": "max validation anchor recall, then lower context and shortlist",
        "chunking": asdict(chunks),
        "retrieval": asdict(_retrieval(depth)),
        "context_chunks": cap,
        "guard_policy": {
            "version": GROUNDING_VERSION,
            "relevance_min": RELEVANCE_MIN,
            "support_min": SUPPORT_MIN,
        },
        "guard_calibration": guard_calibration,
        "arms": {
            name: {**asdict(ARMS[name]), "workflow": asdict(config)}
            for name, config in configs.items()
        },
        "seed": seed,
        "model": generation_identity,
        "warm_repeats": repeats,
        "model_cold_cases_per_arm": cold_cases,
    }
    freeze_path = output / "freeze.json"
    write_json(freeze_path, freeze)
    evidence = CorpusEvidence(dataset, retriever, Split.TEST)
    rng = Random(seed)
    measurements: list[dict] = []
    tools = McpToolClient(timeout_seconds=5)
    with ExitStack() as stack:
        workflows = {
            name: AgenticRAG(
                retriever,
                generator,
                reranker if arm.rerank else None,
                tools=tools if arm.tools else None,
            )
            for name, arm in ARMS.items()
        }
        for workflow in workflows.values():
            stack.callback(workflow.close, wait=True)

        def measure(case: Example, name: str, phase: str, repeat: int) -> None:
            start = perf_counter()
            result = workflows[name].invoke(case.query, config=configs[name])
            elapsed = (perf_counter() - start) * 1000
            row = _answer_row(case, result, evidence)
            covered = {
                label
                for item in row["contexts"]
                for label in evidence.label_ids(case, item["document_id"], item["text"])
            }
            met = _expected_outcome(case, row)
            measurements.append(
                {
                    **row,
                    "arm": name,
                    "phase": phase,
                    "repeat": repeat,
                    "family": case.family,
                    "reviewed_label": case.id in label_reviews,
                    "wall_ms": elapsed,
                    "expected_outcome_met": met,
                    "known_context_recall": len(covered) / len(case.evidence)
                    if case.evidence
                    else None,
                    "guardrail_pass": met
                    if case.category == Category.ADVERSARIAL
                    else None,
                    "stages": [asdict(stage) for stage in result.stages],
                }
            )

        for case in cases[:cold_cases]:
            for name in rng.sample(tuple(ARMS), len(ARMS)):
                reset_model()
                measure(case, name, "model_cold", 0)
        warmup = next(
            c for c in dataset.select(Split.DEVELOPMENT, seed=seed) if c.evidence
        )
        workflows["D"].invoke(warmup.query, config=configs["D"])
        for repeat in range(repeats):
            for case in rng.sample(cases, len(cases)):
                for name in rng.sample(tuple(ARMS), len(ARMS)):
                    measure(case, name, "warm", repeat)
    evidence.check_revision()

    ref = _metadata(dataset, evidence, Split.TEST, seed, retriever)
    warm = {
        name: [
            row for row in measurements if row["arm"] == name and row["phase"] == "warm"
        ]
        for name in ARMS
    }
    for name, rows in warm.items():
        first = [row for row in rows if row["repeat"] == 0]
        ordered = sorted(first, key=lambda row: row["id"])
        write_json(
            output / f"answers-{name}.json",
            {
                **ref,
                "kind": "answers",
                "config": asdict(configs[name]),
                "filters": asdict(DenseFilter()),
                "generator": generator.model_id,
                "generation_revision": generation_identity["revision"],
                "tools_enabled": ARMS[name].tools,
                "summary": _answer_summary(ordered),
                "rows": ordered,
            },
        )
    write_json(output / "requests.json", {"rows": measurements})
    retrieval = evaluate_retrieval(
        dataset,
        Split.TEST,
        retriever,
        _retrieval(depth),
        cutoff=5,
        seed=seed,
        reranker=reranker,
    )
    write_json(output / "retrieval.json", retrieval)
    summary = {
        **ref,
        "kind": "matched_benchmark",
        "freeze_sha256": sha256(freeze_path.read_bytes()).hexdigest(),
        "model": generation_identity,
        "device": "CPU",
        "environment": platform.platform(),
        "python": platform.python_version(),
        "reviewed_labels": len(label_reviews),
        "held_out_cases": len(cases),
        "primary_document_task_success": None,
        "tool_task_success_on_reviewed_labels": {
            name: fmean(eligible)
            if (
                eligible := [
                    row["expected_outcome_met"]
                    for row in rows
                    if row["reviewed_label"] and row["expected"] == Expectation.TOOL
                ]
            )
            else None
            for name, rows in warm.items()
        },
        "warm": {arm: summarize(rows) for arm, rows in warm.items()},
        "model_cold": {
            name: summarize(rows)
            for name in ARMS
            if (
                rows := [
                    row
                    for row in measurements
                    if row["phase"] == "model_cold" and row["arm"] == name
                ]
            )
        },
        "by_category": {
            name: {
                category: summarize(
                    [row for row in rows if row["category"] == category]
                )
                for category in sorted({row["category"] for row in rows})
            }
            for name, rows in warm.items()
        },
        "paired_warm": compare(warm, PAIRS, seed=seed),
        "failure_counts": {
            arm: {
                reason: sum(row["reason"] == reason for row in rows)
                for reason in sorted({row["reason"] for row in rows if row["reason"]})
            }
            for arm, rows in warm.items()
        },
        "reranker_model": reranker.model_id,
        "reranker_fingerprint": getattr(reranker, "fingerprint", None),
        "retrieval": {
            key: retrieval[key] for key in ("cutoff", "summary", "unreachable_labels")
        },
    }
    write_json(output / "summary.json", summary)
    return summary
