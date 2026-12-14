"""Commands for single-pass answering and the matched reranking comparison."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

from ..ingestion.store import CorpusStore
from ..observability.cli import add_trace_arguments, request_telemetry
from ..retrieval.cli import add_filter_arguments, add_index_arguments, open_index

COMMANDS = frozenset(
    {"answer", "agent", "rerank-benchmark", "adaptive-benchmark", "eval-answers"}
)


def add_commands(commands: argparse._SubParsersAction) -> None:
    answer = commands.add_parser("answer", help="Run single-pass RAG")
    agent = commands.add_parser("agent", help="Run bounded LangGraph routing and QA")
    batch = commands.add_parser(
        "eval-answers", help="Capture a frozen split's workflow answers"
    )
    for parser in (answer, agent, batch):
        _answer_arguments(parser, query=parser is not batch)
        add_trace_arguments(parser)
    for parser in (agent, batch):
        _agent_arguments(parser)
    batch.add_argument("dataset", type=Path)
    batch.add_argument(
        "--split", choices=("development", "validation", "test"), default="development"
    )
    batch.add_argument("--limit-examples", type=int)
    batch.add_argument("--generation-revision")

    benchmark = commands.add_parser(
        "rerank-benchmark", help="Compare fixed candidates before and after reranking"
    )
    benchmark.add_argument("cases", type=Path)
    benchmark.add_argument("--manifest", type=Path, default=Path("corpus/sources.json"))
    benchmark.add_argument("--limit", type=int, default=5)
    benchmark.add_argument("--repeats", type=int, default=3)

    adaptive = commands.add_parser(
        "adaptive-benchmark",
        help="Compare fixed and adaptive evidence coverage before generation",
    )
    adaptive.add_argument("cases", type=Path)
    adaptive.add_argument("--manifest", type=Path, default=Path("corpus/sources.json"))
    adaptive.add_argument("--repeats", type=int, default=3)
    adaptive.add_argument("--context-chunks", type=int, default=2)
    adaptive.add_argument("--prompt-bytes", type=int, default=7000)
    adaptive.add_argument("--max-retrieval-calls", type=int, default=3)
    adaptive.add_argument("--max-steps", type=int, default=16)
    adaptive.add_argument("--max-duration", type=float, default=30.0)

    for parser in (answer, agent, batch, benchmark, adaptive):
        add_index_arguments(parser)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--reranker-dir", type=Path, required=parser is benchmark)
        parser.add_argument("--reranker-batch-size", type=int, default=8)
        parser.add_argument("--reranker-threads", type=int, default=2)
        parser.add_argument("--shortlist", type=int, default=12)
        parser.add_argument("--candidates", type=int, default=40)


def _agent_arguments(agent: argparse.ArgumentParser) -> None:
    agent.add_argument(
        "--routing",
        choices=("fixed", "deterministic", "model"),
        default="deterministic",
    )
    agent.add_argument("--max-steps", type=int, default=16)
    agent.add_argument("--max-retrieval-calls", type=int, default=2)
    agent.add_argument("--max-model-calls", type=int, default=2)
    agent.add_argument("--max-input-tokens", type=int, default=8192)
    agent.add_argument("--max-output-tokens", type=int, default=256)
    agent.add_argument("--max-duration", type=float, default=30.0)
    agent.add_argument("--max-query-bytes", type=int, default=2048)
    agent.add_argument(
        "--verify-evidence",
        action="store_true",
        help="Screen content and verify claim-level evidence before answering",
    )
    agent.add_argument(
        "--mcp-tools", action="store_true", help="Enable permitted local MCP tools"
    )
    agent.add_argument("--max-tool-calls", type=int, default=1)
    agent.add_argument("--tool-timeout", type=float, default=5.0)
    agent.add_argument(
        "--adaptive-retrieval",
        action="store_true",
        help="Enable bounded rewriting, decomposition and multi-hop search",
    )


def _answer_arguments(answer: argparse.ArgumentParser, *, query: bool) -> None:
    if query:
        answer.add_argument("query")
    answer.add_argument("--mode", choices=("bm25", "dense", "hybrid"), default="hybrid")
    answer.add_argument(
        "--provider", choices=("ollama", "openai-compatible", "mock"), default="ollama"
    )
    answer.add_argument("--generation-url")
    answer.add_argument("--generation-model")
    answer.add_argument("--temperature", type=float, default=0.0)
    answer.add_argument("--context-window", type=int, default=4096)
    answer.add_argument("--output-tokens", type=int, default=192)
    answer.add_argument("--generation-timeout", type=float, default=60.0)
    answer.add_argument(
        "--generation-retries",
        type=int,
        default=1,
        help="Transport retries for the single-pass baseline",
    )
    answer.add_argument("--openai-json-object", action="store_true")
    answer.add_argument("--openai-legacy-token-field", action="store_true")
    answer.add_argument("--openai-send-seed", action="store_true")
    answer.add_argument("--prompt-bytes", type=int, default=7000)
    answer.add_argument("--context-chunks", type=int, default=4)
    answer.add_argument("--exact", action="store_true")
    add_filter_arguments(answer)


def execute(args: argparse.Namespace, store: CorpusStore) -> object:
    with open_index(args, store) as index:
        from ..retrieval.dense import DenseFilter
        from ..retrieval.hybrid import QdrantRetriever, RetrievalConfig, RetrievalMode
        from ..retrieval.rerank import FastEmbedReranker

        config = RetrievalConfig(
            limit=args.shortlist,
            candidate_limit=args.candidates,
            exact=args.command in {"rerank-benchmark", "adaptive-benchmark"}
            or args.exact,
        )
        retriever = QdrantRetriever(index)
        if args.command == "adaptive-benchmark":
            try:
                from ..workflow.benchmark import compare_adaptive
                from ..workflow.budget import WorkflowLimits
            except ModuleNotFoundError as exc:
                raise ValueError(
                    "Install workflow dependencies with uv sync --locked --extra agent"
                ) from exc
            from .baseline import BaselineConfig

            if args.reranker_dir is not None:
                raise ValueError("The adaptive comparison uses first-stage ranking")
            return asdict(
                compare_adaptive(
                    retriever,
                    args.cases,
                    args.manifest,
                    BaselineConfig(
                        retrieval=config,
                        max_context_chunks=args.context_chunks,
                        max_prompt_bytes=args.prompt_bytes,
                    ),
                    WorkflowLimits(
                        max_steps=args.max_steps,
                        max_retrieval_calls=args.max_retrieval_calls,
                        max_duration_seconds=args.max_duration,
                    ),
                    seed=args.seed,
                    repeats=args.repeats,
                )
            )
        reranker = (
            FastEmbedReranker(
                args.reranker_dir,
                batch_size=args.reranker_batch_size,
                threads=args.reranker_threads,
            )
            if args.reranker_dir is not None
            else None
        )
        if args.command == "rerank-benchmark":
            from .benchmark import compare_reranking, load_cases

            if reranker is None:
                raise ValueError("Reranking benchmark requires a local cross-encoder")
            return asdict(
                compare_reranking(
                    retriever,
                    reranker,
                    load_cases(args.cases, args.manifest),
                    config,
                    limit=args.limit,
                    repeats=args.repeats,
                    seed=args.seed,
                )
            )

        import httpx

        from .baseline import BaselineConfig, BaselineRAG
        from .providers import (
            GenerationConfig,
            MockGenerator,
            OllamaGenerator,
            OpenAICompatibleGenerator,
        )

        pipeline_config = BaselineConfig(
            mode=RetrievalMode(args.mode),
            retrieval=config,
            max_context_chunks=args.context_chunks,
            max_prompt_bytes=args.prompt_bytes,
            generation=GenerationConfig(
                args.temperature,
                args.output_tokens,
                args.context_window,
                args.seed,
            ),
        )
        filters = DenseFilter(
            args.document_id, args.source, args.version, args.domain, args.page
        )

        def run_answer(generator):
            with request_telemetry(args) as telemetry:
                return run_with_telemetry(generator, telemetry)

        def run_with_telemetry(generator, telemetry):
            if args.command == "answer":
                rag = BaselineRAG(retriever, generator, reranker, telemetry=telemetry)
                record = asdict(
                    rag.answer(args.query, config=pipeline_config, filters=filters)
                )
                if record["telemetry"] is None:
                    record.pop("telemetry")
                return record
            try:
                from ..workflow.budget import WorkflowLimits
                from ..workflow.graph import AgenticRAG, WorkflowConfig
                from ..workflow.routing import RoutingMode
            except ModuleNotFoundError as exc:
                raise ValueError(
                    "Install workflow dependencies with uv sync --locked --extra agent"
                ) from exc

            workflow_config = WorkflowConfig(
                routing=RoutingMode(args.routing),
                baseline=pipeline_config,
                limits=WorkflowLimits(
                    max_steps=args.max_steps,
                    max_retrieval_calls=args.max_retrieval_calls,
                    max_model_calls=args.max_model_calls,
                    max_input_tokens=args.max_input_tokens,
                    max_output_tokens=args.max_output_tokens,
                    max_duration_seconds=args.max_duration,
                    max_tool_calls=args.max_tool_calls,
                ),
                max_query_bytes=args.max_query_bytes,
                adaptive_retrieval=args.adaptive_retrieval,
                verify_evidence=args.verify_evidence,
            )
            tools = None
            if args.mcp_tools:
                try:
                    from ..tools.client import McpToolClient
                except ModuleNotFoundError as exc:
                    raise ValueError(
                        "Install MCP dependencies with uv sync --locked --extra agent --extra tools"
                    ) from exc
                tools = McpToolClient(timeout_seconds=args.tool_timeout)
            workflow = AgenticRAG(
                retriever, generator, reranker, tools=tools, telemetry=telemetry
            )
            try:
                if args.command == "eval-answers":
                    from ..evaluation.dataset import Split, load_dataset
                    from ..evaluation.runs import evaluate_answers

                    revision = args.generation_revision or (
                        generator.model_id if args.provider == "mock" else None
                    )
                    if not revision or not revision.strip():
                        raise ValueError(
                            "Answer evaluation requires --generation-revision for a real model"
                        )
                    report = evaluate_answers(
                        load_dataset(args.dataset),
                        Split(args.split),
                        retriever,
                        workflow,
                        workflow_config,
                        filters,
                        seed=args.seed,
                        limit=args.limit_examples,
                    )
                    return {
                        **report,
                        "generation_provider": args.provider,
                        "generation_revision": revision,
                    }
                record = asdict(
                    workflow.invoke(args.query, config=workflow_config, filters=filters)
                )
                record["answer"].pop("telemetry")
                if record["telemetry"] is None:
                    record.pop("telemetry")
                return record
            finally:
                workflow.close()

        if args.provider == "mock":
            return run_answer(MockGenerator())
        is_ollama = args.provider == "ollama"
        base = args.generation_url or (
            os.getenv("RAG_OLLAMA_URL", "http://127.0.0.1:11434")
            if is_ollama
            else os.getenv("RAG_OPENAI_URL", "http://127.0.0.1:8080/v1")
        )
        model = args.generation_model or ("qwen2.5:0.5b" if is_ollama else None)
        if model is None:
            raise ValueError("OpenAI-compatible generation requires --generation-model")
        try:
            endpoint = httpx.URL(base)
        except httpx.InvalidURL as exc:
            raise ValueError("Generation URL must be a valid HTTP(S) endpoint") from exc
        if endpoint.scheme not in {"http", "https"} or not endpoint.host:
            raise ValueError("Generation URL must be a valid HTTP(S) endpoint")
        key = os.getenv("RAG_OPENAI_API_KEY") if not is_ollama else None
        headers = {"Authorization": f"Bearer {key}"} if key else None
        with httpx.Client(
            base_url=endpoint, headers=headers, trust_env=False
        ) as client:
            if is_ollama:
                generator = OllamaGenerator(
                    client,
                    model,
                    timeout=args.generation_timeout,
                    retries=args.generation_retries,
                )
            else:
                generator = OpenAICompatibleGenerator(
                    client,
                    model,
                    timeout=args.generation_timeout,
                    retries=args.generation_retries,
                    json_object=args.openai_json_object,
                    legacy_token_field=args.openai_legacy_token_field,
                    send_seed=args.openai_send_seed,
                )
            return run_answer(generator)
