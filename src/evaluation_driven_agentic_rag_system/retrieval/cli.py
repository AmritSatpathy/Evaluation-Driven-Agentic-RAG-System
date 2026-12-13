"""Retrieval commands, with optional dependencies imported when executed."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from ..ingestion.store import CorpusStore
from .embeddings import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    Distance,
    FastEmbedProvider,
)

if TYPE_CHECKING:
    from .dense import QdrantDenseIndex

COMMANDS = frozenset(
    {
        "dense-index",
        "dense-search",
        "dense-benchmark",
        "retrieval-index",
        "retrieval-search",
        "retrieval-benchmark",
    }
)


def add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    for name in ("document-id", "domain", "source", "version"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--page", type=int)


def add_commands(commands: argparse._SubParsersAction) -> None:
    sync = commands.add_parser(
        "dense-index", help="Synchronize a versioned Qdrant index"
    )
    sync.add_argument("--index-batch-size", type=int, default=32)

    search = commands.add_parser("dense-search", help="Search the current dense index")
    search.add_argument("query")
    search.add_argument("--exact", action="store_true")
    add_filter_arguments(search)

    benchmark = commands.add_parser(
        "dense-benchmark", help="Compare HNSW to exact vector search"
    )
    benchmark.add_argument(
        "queries", type=Path, help="JSON file with an array of query strings"
    )
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--repeats", type=int, default=3)
    for parser in (search, benchmark):
        parser.add_argument("--limit", type=int, default=10)
        parser.add_argument("--hnsw-ef", type=int, default=64)

    retrieval_sync = commands.add_parser(
        "retrieval-index",
        help="Synchronize the index and enable native BM25",
    )
    retrieval_sync.add_argument("--index-batch-size", type=int, default=32)
    retrieval_search = commands.add_parser(
        "retrieval-search",
        help="Search with BM25, dense vectors or hybrid RRF",
    )
    retrieval_search.add_argument("query")
    retrieval_search.add_argument(
        "--mode", choices=("bm25", "dense", "hybrid"), default="hybrid"
    )
    retrieval_search.add_argument("--exact", action="store_true")
    retrieval_search.add_argument("--group-by-document", action="store_true")
    retrieval_search.add_argument("--hnsw-ef", type=int, default=64)
    add_filter_arguments(retrieval_search)

    comparison = commands.add_parser(
        "retrieval-benchmark",
        help="Compare BM25, exact dense and hybrid on document labels",
    )
    comparison.add_argument("cases", type=Path)
    comparison.add_argument(
        "--manifest", type=Path, default=Path("corpus/sources.json")
    )
    comparison.add_argument("--seed", type=int, default=42)
    comparison.add_argument("--repeats", type=int, default=3)
    comparison.set_defaults(exact=True, group_by_document=True, hnsw_ef=64)
    for parser, limit in ((retrieval_search, 10), (comparison, 3)):
        parser.add_argument("--limit", type=int, default=limit)
        parser.add_argument("--candidates", type=int, default=40)
        parser.add_argument("--bm25-k1", type=float, default=1.2)
        parser.add_argument("--bm25-b", type=float, default=0.75)
        parser.add_argument("--rrf-k", type=int, default=60)
        parser.add_argument("--bm25-weight", type=float, default=1.0)
        parser.add_argument("--dense-weight", type=float, default=1.0)

    for parser in (
        sync,
        search,
        benchmark,
        retrieval_sync,
        retrieval_search,
        comparison,
    ):
        add_index_arguments(parser)


def add_index_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--qdrant-url", default=os.getenv("RAG_QDRANT_URL", "http://127.0.0.1:6333")
    )
    parser.add_argument("--qdrant-timeout", type=int, default=15)
    parser.add_argument("--namespace", default="rag")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--query-prefix")
    parser.add_argument("--distance", choices=list(Distance), default=Distance.COSINE)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-threads", type=int, default=2)


@contextmanager
def open_index(
    args: argparse.Namespace, store: CorpusStore
) -> Iterator[QdrantDenseIndex]:
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.http.exceptions import (
            ResponseHandlingException,
            UnexpectedResponse,
        )

        from .dense import IndexNotReady, QdrantDenseIndex
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Install dense retrieval dependencies with uv sync --locked --extra dense"
        ) from exc

    if args.qdrant_timeout < 1:
        raise ValueError("Qdrant timeout must be positive")
    revision = args.revision
    if revision is None:
        if args.model != DEFAULT_MODEL:
            raise ValueError("An alternate embedding model requires --revision")
        revision = DEFAULT_MODEL_REVISION
    provider = FastEmbedProvider(
        args.model_dir,
        model=args.model,
        revision=revision,
        batch_size=args.embedding_batch_size,
        threads=args.embedding_threads,
        query_prefix=args.query_prefix,
        distance=Distance(args.distance),
    )
    client = QdrantClient(
        url=args.qdrant_url,
        api_key=os.getenv("RAG_QDRANT_API_KEY"),
        timeout=args.qdrant_timeout,
    )
    try:
        index = QdrantDenseIndex(
            store,
            client,
            provider,
            namespace=args.namespace,
            batch_size=getattr(args, "index_batch_size", 32),
        )
        yield index
    except IndexNotReady as exc:
        raise ValueError(str(exc)) from exc
    except UnexpectedResponse as exc:
        raise ValueError(f"Qdrant returned HTTP {exc.status_code}") from exc
    except ResponseHandlingException as exc:
        raise ValueError(
            f"Qdrant connection failed ({type(exc.source).__name__})"
        ) from exc
    finally:
        client.close()


def execute(args: argparse.Namespace, store: CorpusStore) -> object:
    with open_index(args, store) as index:
        from .benchmark import compare_exact_hnsw
        from .comparison import compare_retrievers, load_relevance_cases
        from .dense import DenseFilter
        from .hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode
        from .lexical import Bm25Config

        if args.command in {"dense-index", "retrieval-index"}:
            return asdict(index.sync(enable_bm25=args.command == "retrieval-index"))
        if args.command == "dense-search":
            hits = index.search(
                args.query,
                limit=args.limit,
                exact=args.exact,
                hnsw_ef=args.hnsw_ef,
                filters=DenseFilter(
                    args.document_id, args.source, args.version, args.domain, args.page
                ),
            )
            return [asdict(hit) for hit in hits]
        if args.command in {"retrieval-search", "retrieval-benchmark"}:
            config = RetrievalConfig(
                limit=args.limit,
                candidate_limit=args.candidates,
                group_by_document=args.group_by_document,
                exact=args.exact,
                hnsw_ef=args.hnsw_ef,
                bm25=Bm25Config(args.bm25_k1, args.bm25_b),
                rrf_k=args.rrf_k,
                bm25_weight=args.bm25_weight,
                dense_weight=args.dense_weight,
            )
            retriever = QdrantRetriever(index)
            if args.command == "retrieval-search":
                hits = retriever.search(
                    args.query,
                    mode=RetrievalMode(args.mode),
                    config=config,
                    filters=DenseFilter(
                        args.document_id,
                        args.source,
                        args.version,
                        args.domain,
                        args.page,
                    ),
                )
                return [asdict(hit) for hit in hits]
            return asdict(
                compare_retrievers(
                    retriever,
                    load_relevance_cases(args.cases, args.manifest),
                    config,
                    seed=args.seed,
                    repeats=args.repeats,
                    relevance_file_sha256=sha256(args.cases.read_bytes()).hexdigest(),
                )
            )
        queries = json.loads(args.queries.read_text(encoding="utf-8"))
        if not isinstance(queries, list) or any(
            not isinstance(query, str) for query in queries
        ):
            raise ValueError("Expected a JSON array of query strings")
        return asdict(
            compare_exact_hnsw(
                index,
                queries,
                limit=args.limit,
                hnsw_ef=args.hnsw_ef,
                repeats=args.repeats,
                seed=args.seed,
            )
        )
