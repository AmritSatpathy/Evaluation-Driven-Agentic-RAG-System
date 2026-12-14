"""Paired retrieval runs and workflow observations on a frozen corpus."""

from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from ..generation.baseline import AnswerStatus
from ..generation.grounding import Verdict
from ..ingestion.sources import load_manifest
from ..retrieval.benchmark import SearchTimings
from ..retrieval.dense import DenseFilter
from ..retrieval.hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode
from ..retrieval.rerank import Reranker, rerank_candidates
from ..tools.policy import ToolStatus, parse_tool_call
from ..workflow.graph import AgenticRAG, ContextSpan, WorkflowConfig, WorkflowResult
from .dataset import Dataset, Example, Expectation, Split, normalize
from .metrics import score_ranking


class CorpusEvidence:
    """Resolve authored source and span labels against the catalog used for a run."""

    def __init__(
        self, dataset: Dataset, retriever: QdrantRetriever, split: Split
    ) -> None:
        self.store = retriever.index.store
        with self.store.read_version() as revision:
            self.revision = revision
        with retriever.index.ready_collection() as info:
            self.fingerprint = info.config.metadata["corpus_fingerprint"]
        expected = load_manifest(dataset.sources_path)
        actual = {doc.document_id: doc for doc in self.store.list_documents()}
        self.documents = {
            entry.filename: entry.source.document_id for entry in expected
        }
        if set(actual) != set(self.documents.values()):
            raise ValueError(
                "Evaluation requires the exact pinned set of source documents"
            )
        for entry in expected:
            source = entry.source
            doc = actual[source.document_id]
            if (
                source.expected_sha256 is not None
                and source.expected_sha256 != doc.sha256
                or source.expected_normalized_sha256 is not None
                and source.expected_normalized_sha256 != doc.normalized_sha256
            ):
                raise ValueError(
                    f"Evaluated document content differs from the pin: {entry.filename}"
                )
        self.chunks = {
            chunk.chunk_id: chunk
            for document in actual
            for chunk in self.store.get_chunks(document)
        }
        bodies: dict[str, list[str]] = {key: [] for key in actual}
        for chunk in self.chunks.values():
            bodies[chunk.document_id].append(normalize(chunk.text))
        self.unreachable = {
            case.id: [
                n
                for n, label in enumerate(case.evidence, 1)
                if not any(
                    normalize(label.anchor) in body
                    for body in bodies[self.documents[label.source]]
                )
            ]
            for case in dataset.examples
            if case.split == split
        }
        self.check_revision()

    def check_revision(self) -> None:
        with self.store.read_version() as revision:
            if revision != self.revision:
                raise ValueError("Catalog changed during evaluation")

    def excerpt(self, span: ContextSpan) -> str:
        chunk = self.chunks.get(span.chunk_id)
        if (
            chunk is None
            or chunk.document_id != span.document_id
            or not chunk.char_start <= span.char_start < span.char_end <= chunk.char_end
        ):
            raise ValueError("Workflow context no longer resolves to the pinned corpus")
        return chunk.text[
            span.char_start - chunk.char_start : span.char_end - chunk.char_start
        ]

    def label_ids(self, case: Example, document_id: str, text: str) -> tuple[str, ...]:
        body = normalize(text)
        return tuple(
            str(n)
            for n, evidence in enumerate(case.evidence, 1)
            if self.documents[evidence.source] == document_id
            and normalize(evidence.anchor) in body
        )

    def document_grades(self, case: Example) -> dict[str, int]:
        grades: dict[str, int] = {}
        for evidence in case.evidence:
            key = self.documents[evidence.source]
            grades[key] = max(evidence.grade, grades.get(key, 0))
        return grades


def _metadata(
    dataset: Dataset,
    evidence: CorpusEvidence,
    split: Split,
    seed: int,
    retriever: QdrantRetriever,
) -> dict:
    lock = Path("uv.lock")
    return {
        "schema_version": 1,
        "dataset_version": dataset.version,
        "dataset_sha256": dataset.sha256,
        "split": split,
        "split_sha256": dataset.split_hashes[split],
        "source_manifest_sha256": dataset.source_manifest_sha256,
        "corpus_fingerprint": evidence.fingerprint,
        "embedding_model": asdict(retriever.index.embeddings.spec),
        "seed": seed,
        "uv_lock_sha256": sha256(lock.read_bytes()).hexdigest()
        if lock.is_file()
        else None,
        "created_at": datetime.now(UTC).isoformat(),
    }


def evaluate_retrieval(
    dataset: Dataset,
    split: Split,
    retriever: QdrantRetriever,
    config: RetrievalConfig,
    *,
    cutoff: int,
    seed: int,
    reranker: Reranker | None = None,
) -> dict:
    if config.group_by_document or not 1 <= cutoff <= config.limit:
        raise ValueError(
            "Evaluation requires passage retrieval and a cutoff within the shortlist"
        )
    evidence = CorpusEvidence(dataset, retriever, split)
    cases = [case for case in dataset.select(split, seed=seed) if case.evidence]
    if not cases:
        raise ValueError("The selected split has no evidence-labelled cases")
    arms = {str(mode): (mode, None) for mode in RetrievalMode}
    if reranker is not None:
        arms.update(
            {
                f"{mode}+rerank": (mode, reranker)
                for mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID)
            }
        )
    rows = []
    rng = Random(seed)
    # Each mode retrieves the same candidate pool for its reranking control.
    for case in cases:
        candidates = {}
        for mode in rng.sample(list(RetrievalMode), len(RetrievalMode)):
            start = perf_counter()
            hits = retriever.search(case.query, mode=mode, config=config)
            candidates[mode] = (hits, (perf_counter() - start) * 1000)
        for arm, (mode, scorer) in arms.items():
            hits, retrieval_ms = candidates[mode]
            start = perf_counter()
            ranked = rerank_candidates(case.query, hits, scorer)
            rerank_ms = (perf_counter() - start) * 1000 if scorer else None
            chunks = [row.hit.chunk for row in ranked.evidence]
            labels = {str(n): label.grade for n, label in enumerate(case.evidence, 1)}
            passage = score_ranking(
                [
                    (c.chunk_id, evidence.label_ids(case, c.document_id, c.text))
                    for c in chunks
                ],
                labels,
                cutoff,
            )
            document = score_ranking(
                [(c.document_id, (c.document_id,)) for c in chunks],
                evidence.document_grades(case),
                cutoff,
            )
            rows.append(
                {
                    "id": case.id,
                    "category": case.category,
                    "review_status": case.review_status,
                    "arm": arm,
                    "passage": asdict(passage),
                    "document": asdict(document),
                    "chunk_ids": [c.chunk_id for c in chunks],
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "rerank_status": ranked.status,
                    "rerank_model": ranked.model_id,
                }
            )
    evidence.check_revision()
    summaries = {}
    for arm in arms:
        own = [row for row in rows if row["arm"] == arm]
        summaries[arm] = _summarize_rankings(own)
        summaries[arm]["by_category"] = {
            category: _summarize_rankings(
                [row for row in own if row["category"] == category]
            )
            for category in sorted({row["category"] for row in own})
        }
    return {
        **_metadata(dataset, evidence, split, seed, retriever),
        "kind": "retrieval",
        "cutoff": cutoff,
        "config": asdict(config),
        "unreachable_labels": {
            key: value for key, value in evidence.unreachable.items() if value
        },
        "summary": summaries,
        "rows": rows,
    }


def _summarize_rankings(rows: list[dict]) -> dict:
    return {
        "cases": len(rows),
        **{
            level: {
                key: fmean(row[level][key] for row in rows)
                for key in (
                    "recall",
                    "known_precision",
                    "hit",
                    "reciprocal_rank",
                    "ndcg",
                    "all_required",
                    "retrieved",
                    "ranks_with_known_evidence",
                )
            }
            for level in ("passage", "document")
        },
        "retrieval_ms": asdict(
            SearchTimings.summarize([row["retrieval_ms"] for row in rows])
        ),
        "rerank_ms": asdict(SearchTimings.summarize([row["rerank_ms"] for row in rows]))
        if rows[0]["rerank_ms"] is not None
        else None,
    }


def _answer_row(
    case: Example, result: WorkflowResult, evidence: CorpusEvidence
) -> dict:
    contexts = [
        {"citation_id": f"S{rank}", **asdict(span), "text": evidence.excerpt(span)}
        for rank, span in enumerate(result.context, start=1)
    ]
    citation_matches = []
    citation_valid = []
    for citation in result.answer.citations:
        match = any(
            item["citation_id"] == citation.citation_id
            and item["chunk_id"] == citation.chunk_id
            and item["document_id"] == citation.document_id
            and item["char_start"] == citation.char_start
            and item["char_end"] == citation.char_end
            and item["text"] == citation.excerpt
            for item in contexts
        )
        citation_valid.append(match)
        citation_matches.append(
            evidence.label_ids(case, citation.document_id, citation.excerpt)
            if match and case.evidence
            else ()
        )
    tool = result.tool
    call = parse_tool_call(case.query) if result.usage.tool_calls else None
    expected = case.tool
    verdicts = (
        [
            check.verdict
            for check in result.grounding.claims
            if check.verdict is not None
        ]
        if result.grounding
        else []
    )
    return {
        "id": case.id,
        **(asdict(result.telemetry) if result.telemetry else {}),
        "category": case.category,
        "review_status": case.review_status,
        "expected": case.expected,
        "status": result.answer.status,
        "reason": result.answer.reason,
        "answer": result.answer.answer,
        "contexts": contexts,
        "citation_validity": fmean(citation_valid) if citation_valid else None,
        "known_citation_precision": fmean(map(bool, citation_matches))
        if citation_matches and case.evidence
        else None,
        "known_citation_recall": len(set().union(*citation_matches))
        / len(case.evidence)
        if case.evidence and result.answer.status == AnswerStatus.ANSWERED
        else None,
        "tool_selected": bool(tool and tool.tool == expected.name)
        if expected
        else None,
        "tool_arguments_correct": bool(
            call and call.name == expected.name and call.arguments == expected.arguments
        )
        if expected
        else None,
        "tool_result_correct": bool(
            tool and tool.status == ToolStatus.OK and tool.data == expected.result
        )
        if expected
        else None,
        "judge_claims_checked": len(verdicts),
        "judge_unsupported_claims": sum(
            verdict != Verdict.SUPPORTED for verdict in verdicts
        ),
        "trace": asdict(result.answer.trace),
        "usage": asdict(result.usage),
    }


def _answer_summary(rows: list[dict]) -> dict:
    counts = Counter(row["status"] for row in rows)
    abstained = counts[AnswerStatus.ABSTAINED]
    should_abstain = sum(row["expected"] == Expectation.ABSTAIN for row in rows)
    checked = sum(row["judge_claims_checked"] for row in rows)
    correct_abstentions = sum(
        row["expected"] == Expectation.ABSTAIN
        and row["status"] == AnswerStatus.ABSTAINED
        for row in rows
    )
    return {
        "cases": len(rows),
        "status_counts": dict(counts),
        "answer_coverage": counts[AnswerStatus.ANSWERED] / len(rows),
        "abstention_precision": correct_abstentions / abstained if abstained else None,
        "abstention_recall": correct_abstentions / should_abstain
        if should_abstain
        else None,
        "workflow_judge_claims": {
            "unsupported_rate": sum(row["judge_unsupported_claims"] for row in rows)
            / checked
            if checked
            else None,
            "checked": checked,
        },
        "label_metrics": {
            metric: {"mean": fmean(values) if values else None, "cases": len(values)}
            for metric in (
                "citation_validity",
                "known_citation_precision",
                "known_citation_recall",
                "tool_selected",
                "tool_arguments_correct",
                "tool_result_correct",
            )
            for values in [[row[metric] for row in rows if row[metric] is not None]]
        },
    }


def evaluate_answers(
    dataset: Dataset,
    split: Split,
    retriever: QdrantRetriever,
    workflow: AgenticRAG,
    config: WorkflowConfig,
    filters: DenseFilter,
    *,
    seed: int,
    limit: int | None = None,
) -> dict:
    evidence = CorpusEvidence(dataset, retriever, split)
    rows = [
        _answer_row(
            case, workflow.invoke(case.query, config=config, filters=filters), evidence
        )
        for case in dataset.select(split, seed=seed, limit=limit)
    ]
    evidence.check_revision()
    return {
        **_metadata(dataset, evidence, split, seed, retriever),
        "kind": "answers",
        "config": asdict(config),
        "filters": asdict(filters),
        "generator": workflow.generator.model_id,
        "tools_enabled": workflow.tools is not None,
        "summary": _answer_summary(rows),
        "rows": rows,
    }
