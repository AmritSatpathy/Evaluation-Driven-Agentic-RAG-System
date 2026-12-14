"""Local corpus administration and retrieval commands."""

import argparse
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from urllib.error import URLError

from .evaluation import cli as evaluation_cli
from .generation import cli as generation_cli
from .ingestion.models import ChunkConfig, ChunkStrategy
from .ingestion.sources import DocumentIngestion, load_manifest
from .ingestion.store import CorpusStore
from .observability import cli as telemetry_cli
from .retrieval import cli as retrieval_cli


def _chunk_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--strategy", choices=list(ChunkStrategy), default=ChunkStrategy.HEADING
    )
    parser.add_argument(
        "--size", type=int, help="Chunk size in characters or lexical tokens"
    )
    parser.add_argument(
        "--overlap", type=int, help="Maximum overlap in the selected units"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/corpus.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Ingest a local file")
    ingest.add_argument("file", type=Path)
    ingest.add_argument("--version", required=True)
    _chunk_options(ingest)

    corpus = commands.add_parser(
        "ingest-corpus", help="Ingest a trusted HTTPS manifest or snapshot"
    )
    corpus.add_argument("manifest", type=Path)
    snapshots = corpus.add_mutually_exclusive_group()
    snapshots.add_argument("--snapshot-dir", type=Path)
    snapshots.add_argument("--save-snapshot", type=Path)
    _chunk_options(corpus)

    commands.add_parser("list", help="List indexed documents")
    tool = commands.add_parser("tool", help="Execute a permitted local MCP request")
    tool.add_argument(
        "query", help='For example, "calculate 2 + 2" or "lookup sqlstate 40001"'
    )
    tool.add_argument("--timeout", type=float, default=5.0)
    for name in ("show", "reindex", "delete"):
        command = commands.add_parser(name)
        command.add_argument("document_id")
        if name == "reindex":
            _chunk_options(command)
    retrieval_cli.add_commands(commands)
    generation_cli.add_commands(commands)
    evaluation_cli.add_commands(commands)
    telemetry_cli.add_commands(commands)
    return parser


def _run(args: argparse.Namespace) -> object:
    command = args.command
    if command in evaluation_cli.COMMANDS:
        return evaluation_cli.execute(args)
    if command in telemetry_cli.COMMANDS:
        return telemetry_cli.execute(args)
    if command == "tool":
        from .tools.policy import parse_tool_call

        call = parse_tool_call(args.query.strip()) if len(args.query) <= 2048 else None
        if call is None:
            raise ValueError("Use calculate EXPRESSION or lookup sqlstate CODE")
        try:
            from .tools.client import McpToolClient
        except ModuleNotFoundError as exc:
            raise ValueError(
                "Install MCP dependencies with uv sync --locked --extra tools"
            ) from exc
        return asdict(
            McpToolClient(timeout_seconds=args.timeout).execute(
                call, timeout_seconds=args.timeout
            )
        )
    store = CorpusStore(args.db)
    if command in retrieval_cli.COMMANDS:
        return retrieval_cli.execute(args, store)
    if command in generation_cli.COMMANDS:
        return generation_cli.execute(args, store)
    if command == "list":
        return [asdict(document) for document in store.list_documents()]
    if command == "delete":
        if not store.delete(args.document_id):
            raise KeyError(args.document_id)
        return {"deleted": args.document_id}
    if command == "show":
        document, chunks = store.inspect(args.document_id)
        return {
            "document": asdict(document),
            "chunks": [asdict(chunk) for chunk in chunks],
        }

    config = ChunkConfig.for_strategy(args.strategy, args.size, args.overlap)
    if command == "reindex":
        return asdict(store.reindex(args.document_id, config))
    ingestion = DocumentIngestion(store)
    if command == "ingest":
        return asdict(ingestion.ingest_file(args.file, args.version, config))
    return [
        asdict(
            ingestion.ingest_approved(
                entry,
                config,
                snapshot_dir=args.snapshot_dir,
                save_snapshot=args.save_snapshot,
            )
        )
        for entry in load_manifest(args.manifest)
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _run(args)
    except (KeyError, OSError, TypeError, ValueError, URLError, sqlite3.Error) as exc:
        parser.exit(1, f"rag: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
