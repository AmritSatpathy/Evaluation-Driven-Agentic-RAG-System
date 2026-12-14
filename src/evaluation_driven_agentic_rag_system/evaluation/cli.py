"""Offline dataset, retrieval, RAGAS and blind-review CLI entry points."""

import argparse
import asyncio
import json
from pathlib import Path

from ..ingestion.store import CorpusStore
from ..retrieval.cli import add_index_arguments, open_index
from . import benchmark_audit, benchmark_cli
from .dataset import Split, load_dataset
from .observations import load_answer_run
from .review import compare_review, prepare_review, review_ids

COMMANDS = frozenset(
    {
        "eval-dataset",
        "eval-retrieval",
        "eval-ragas",
        "eval-review-packet",
        "eval-review-compare",
        benchmark_cli.COMMAND,
        benchmark_audit.COMMAND,
        benchmark_cli.LABEL_COMMAND,
        "eval-benchmark-review",
    }
)


def add_commands(commands: argparse._SubParsersAction) -> None:
    show = commands.add_parser(
        "eval-dataset", help="Verify and summarize a frozen evaluation dataset"
    )
    search = commands.add_parser(
        "eval-retrieval", help="Compare retrieval on an evidence-labelled split"
    )
    ragas = commands.add_parser(
        "eval-ragas", help="Score a saved answer run with RAGAS"
    )
    review = commands.add_parser(
        "eval-review-packet", help="Export answers for blind human review"
    )
    compare = commands.add_parser(
        "eval-review-compare", help="Compare human ratings with RAGAS"
    )
    for parser in (show, search, ragas, review, compare):
        parser.add_argument("dataset", type=Path)
    for parser in (ragas, review, compare):
        parser.add_argument("answer_run", type=Path)
    add_index_arguments(search)
    search.add_argument("--split", choices=list(Split), default=Split.DEVELOPMENT)
    search.add_argument("--cutoff", type=int, default=5)
    search.add_argument("--shortlist", type=int, default=12)
    search.add_argument("--candidates", type=int, default=40)
    search.add_argument("--seed", type=int, default=42)
    search.add_argument("--reranker-dir", type=Path)
    ragas.add_argument("--evaluator-url", required=True)
    ragas.add_argument("--evaluator-model", required=True)
    ragas.add_argument("--evaluator-revision", required=True)
    ragas.add_argument(
        "--model-dir", type=Path, required=True, help="Local BGE embedding model"
    )
    ragas.add_argument("--evaluator-timeout", type=float, default=30)
    ragas.add_argument("--evaluator-output-tokens", type=int, default=512)
    ragas.add_argument("--relevancy-strictness", type=int, default=3)
    ragas.add_argument("--seed", type=int, default=42)
    subset = ragas.add_mutually_exclusive_group()
    subset.add_argument(
        "--review-packet", type=Path, help="Score the cases chosen for blind review"
    )
    subset.add_argument(
        "--case-id", action="append", help="Score an explicit saved case, repeatable"
    )
    ragas.add_argument(
        "--metric", action="append", help="Score only the requested metric, repeatable"
    )
    review.add_argument("--seed", type=int, default=42)
    review.add_argument("--limit", type=int, default=6)
    compare.add_argument("ragas_scores", type=Path)
    compare.add_argument("review", type=Path)
    benchmark_cli.add_command(commands)
    benchmark_audit.add_command(commands)
    benchmark_review = commands.add_parser(
        "eval-benchmark-review", help="Prepare or score the blind D/E review"
    )
    benchmark_review.add_argument("dataset", type=Path)
    benchmark_review.add_argument("run_dir", type=Path)
    benchmark_review.add_argument("--label-review", type=Path)
    benchmark_review.add_argument("--ratings", type=Path)
    benchmark_review.add_argument("--plot", action="store_true")


def execute(args: argparse.Namespace) -> dict:
    dataset = load_dataset(args.dataset)
    if args.command == benchmark_audit.COMMAND:
        return benchmark_audit.execute(args, dataset)
    if args.command == benchmark_cli.COMMAND:
        return benchmark_cli.execute(args, dataset)
    if args.command == benchmark_cli.LABEL_COMMAND:
        return benchmark_cli.label_packet(dataset, args.dataset)
    if args.command == "eval-benchmark-review":
        from .benchmark_review import execute_review

        return execute_review(args, dataset)
    if args.command == "eval-dataset":
        return dataset.describe()
    if args.command == "eval-retrieval":
        try:
            from ..retrieval.hybrid import QdrantRetriever, RetrievalConfig
            from ..retrieval.rerank import FastEmbedReranker
            from .runs import evaluate_retrieval
        except ModuleNotFoundError as exc:
            raise ValueError(
                "Install the eval extra for live retrieval evaluation"
            ) from exc
        with open_index(args, CorpusStore(args.db)) as index:
            reranker = (
                FastEmbedReranker(args.reranker_dir) if args.reranker_dir else None
            )
            return evaluate_retrieval(
                dataset,
                Split(args.split),
                QdrantRetriever(index),
                RetrievalConfig(
                    limit=args.shortlist, candidate_limit=args.candidates, exact=True
                ),
                cutoff=args.cutoff,
                seed=args.seed,
                reranker=reranker,
            )
    run, digest, cases = load_answer_run(args.answer_run, dataset)
    if args.command == "eval-review-packet":
        return prepare_review(run, digest, cases, seed=args.seed, limit=args.limit)
    if args.command == "eval-review-compare":
        return compare_review(
            json.loads(args.review.read_bytes()),
            run,
            digest,
            cases,
            json.loads(args.ragas_scores.read_bytes()),
        )
    try:
        from ..retrieval.embeddings import FastEmbedProvider
        from .ragas_runner import METRIC_NAMES, EvaluatorConfig, evaluate_ragas
    except ModuleNotFoundError as exc:
        raise ValueError("Install the eval extra for RAGAS evaluation") from exc
    config = EvaluatorConfig(
        args.evaluator_url,
        args.evaluator_model,
        args.evaluator_revision,
        args.evaluator_timeout,
        args.seed,
        args.evaluator_output_tokens,
        args.relevancy_strictness,
    )
    review_cases = (
        review_ids(json.loads(args.review_packet.read_bytes()), run, digest, cases)
        if args.review_packet
        else None
    )
    if args.case_id:
        review_cases = set(args.case_id)
        if len(review_cases) != len(args.case_id) or review_cases - cases.keys():
            raise ValueError("Select distinct case IDs present in the saved answer run")
    selected = (
        {**run, "rows": [row for row in run["rows"] if row["id"] in review_cases]}
        if review_cases is not None
        else run
    )
    return asyncio.run(
        evaluate_ragas(
            selected,
            digest,
            cases,
            config,
            FastEmbedProvider(args.model_dir),
            metric_names=tuple(args.metric) if args.metric else METRIC_NAMES,
        )
    )
