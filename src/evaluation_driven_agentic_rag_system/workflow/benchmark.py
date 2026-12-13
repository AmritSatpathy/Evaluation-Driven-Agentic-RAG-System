"""Paired context coverage benchmark for fixed and adaptive retrieval."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean

from ..generation.baseline import BaselineConfig
from ..generation.providers import MockGenerator
from ..ingestion.models import Chunk
from ..ingestion.sources import load_manifest
from ..retrieval.benchmark import SearchTimings
from ..retrieval.hybrid import QdrantRetriever
from .budget import WorkflowLimits
from .graph import AgenticRAG, WorkflowConfig, WorkflowResult
from .routing import RoutingMode, classify, preliminary_route


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True, slots=True)
class EvidenceLabel:
    document_id: str
    anchor: str


@dataclass(frozen=True, slots=True)
class ComparisonCase:
    name: str
    query: str
    labels: tuple[EvidenceLabel, ...]


@dataclass(frozen=True, slots=True)
class CaseResult:
    supported_parts: int
    required_parts: int
    retrieval_calls: int
    context_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrategyResult:
    full_coverage_rate: float
    mean_part_recall: float
    mean_retrieval_calls: float
    graph_latency: SearchTimings
    cases: dict[str, CaseResult]


@dataclass(frozen=True, slots=True)
class AdaptiveComparison:
    corpus_fingerprint: str
    case_sha256: str
    seed: int
    repeats: int
    queries: int
    baseline_config: BaselineConfig
    retrieval_limits: WorkflowLimits
    fixed: StrategyResult
    adaptive: StrategyResult
    recovered_cases: tuple[str, ...]
    lost_cases: tuple[str, ...]


def _cases(raw: bytes, manifest: Path) -> list[ComparisonCase]:
    data = json.loads(raw)
    files = {
        entry.filename: entry.source.document_id for entry in load_manifest(manifest)
    }
    rows = (
        data.get("cases")
        if isinstance(data, dict) and data.get("schema_version") == 1
        else None
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a version 1 development file with cases")
    cases = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Each adaptive retrieval case must be an object")
        name, query, supports = row.get("id"), row.get("query"), row.get("supports")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError("Adaptive cases require non-empty string IDs and queries")
        if not isinstance(supports, list) or not supports:
            raise ValueError(f"Missing support labels in case {name}")
        labels = []
        for support in supports:
            if not isinstance(support, dict):
                raise TypeError("Each support label must be an object")
            source, anchor = support.get("source"), support.get("anchor")
            if (
                not isinstance(source, str)
                or source not in files
                or not isinstance(anchor, str)
                or not anchor.strip()
            ):
                raise ValueError(f"Invalid support label in case {name}")
            labels.append(EvidenceLabel(files[source], _normalize(anchor)))
        cases.append(ComparisonCase(name, query, tuple(dict.fromkeys(labels))))
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("Adaptive case IDs must be unique")
    return cases


def _evaluate(
    case: ComparisonCase, result: WorkflowResult, chunks: dict[str, Chunk]
) -> CaseResult:
    selected = []
    for span in result.context:
        if (chunk := chunks.get(span.chunk_id)) is not None:
            start = span.char_start - chunk.char_start
            stop = span.char_end - chunk.char_start
            selected.append((span.document_id, _normalize(chunk.text[start:stop])))
    supported = sum(
        any(doc == label.document_id and label.anchor in text for doc, text in selected)
        for label in case.labels
    )
    return CaseResult(
        supported,
        len(case.labels),
        result.usage.retrieval_calls,
        tuple(span.chunk_id for span in result.context),
    )


def compare_adaptive(
    retriever: QdrantRetriever,
    path: Path,
    manifest: Path,
    baseline: BaselineConfig,
    limits: WorkflowLimits,
    *,
    seed: int,
    repeats: int,
) -> AdaptiveComparison:
    if repeats < 1:
        raise ValueError("Repeat count must be positive")
    raw = path.read_bytes()
    cases = _cases(raw, manifest)
    store = retriever.index.store
    with store.read_version() as version:
        starting_version = version
    with retriever.index.ready_collection() as info:
        fingerprint = str((info.config.metadata or {})["corpus_fingerprint"])
    documents = {label.document_id for case in cases for label in case.labels}
    chunks = {
        chunk.chunk_id: chunk
        for document in documents
        for chunk in store.get_chunks(document)
    }
    for case in cases:
        for label in case.labels:
            if not any(
                chunk.document_id == label.document_id
                and label.anchor in _normalize(chunk.text)
                for chunk in chunks.values()
            ):
                raise ValueError(
                    f"No indexed chunk contains the evidence anchor for {case.name}"
                )
    probe_limits = replace(limits, max_model_calls=0)
    adaptive = WorkflowConfig(
        baseline=baseline, limits=probe_limits, adaptive_retrieval=True
    )
    graph = AgenticRAG(retriever, MockGenerator())
    scores: dict[bool, dict[str, CaseResult]] = {False: {}, True: {}}
    samples: dict[bool, list[float]] = {False: [], True: []}

    def run(case: ComparisonCase, use_adaptive: bool) -> WorkflowResult:
        if use_adaptive:
            return graph.invoke(case.query, config=adaptive)
        decision = preliminary_route(
            classify(case.query),
            RoutingMode.DETERMINISTIC,
            baseline.mode,
            reranker_available=False,
        )
        mode = decision.route.retrieval_mode
        if mode is None:
            raise ValueError(f"Case {case.name} does not select a retrieval route")
        return graph.invoke(
            case.query,
            config=replace(
                adaptive,
                routing=RoutingMode.FIXED,
                baseline=replace(baseline, mode=mode),
            ),
        )

    rng = Random(seed)
    try:
        for case in cases:
            run(case, False)
            run(case, True)
        for _ in range(repeats):
            for case in rng.sample(cases, len(cases)):
                for use_adaptive in rng.sample((False, True), 2):
                    result = run(case, use_adaptive)
                    samples[use_adaptive].append(result.usage.elapsed_ms)
                    scores[use_adaptive].setdefault(
                        case.name, _evaluate(case, result, chunks)
                    )
    finally:
        graph.close()

    with store.read_version() as version:
        if version != starting_version:
            raise ValueError("The corpus changed during the comparison")

    def full(result: CaseResult) -> bool:
        return result.supported_parts == result.required_parts

    def summarize(use_adaptive: bool) -> StrategyResult:
        rows = scores[use_adaptive]
        return StrategyResult(
            fmean(full(row) for row in rows.values()),
            fmean(row.supported_parts / row.required_parts for row in rows.values()),
            fmean(row.retrieval_calls for row in rows.values()),
            SearchTimings.summarize(samples[use_adaptive]),
            rows,
        )

    outcomes = [
        (case.name, full(scores[False][case.name]), full(scores[True][case.name]))
        for case in cases
    ]
    return AdaptiveComparison(
        fingerprint,
        sha256(raw).hexdigest(),
        seed,
        repeats,
        len(cases),
        baseline,
        probe_limits,
        summarize(False),
        summarize(True),
        tuple(name for name, before, after in outcomes if after and not before),
        tuple(name for name, before, after in outcomes if before and not after),
    )
