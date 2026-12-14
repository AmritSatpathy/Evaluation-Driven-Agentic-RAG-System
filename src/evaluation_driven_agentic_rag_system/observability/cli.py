"""Configure safe request logs and verified Langfuse score attachment."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .pricing import load_prices
from .tracing import Telemetry

COMMANDS = frozenset({"trace-check", "trace-scores"})


def add_trace_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trace-log", type=Path, help="Append redacted request traces as JSON Lines"
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Export sampled traces to the configured Langfuse project",
    )
    parser.add_argument("--trace-sample-rate", type=float, default=1.0)
    parser.add_argument(
        "--token-prices", type=Path, help="Dated USD token pricing file"
    )


@contextmanager
def request_telemetry(args: argparse.Namespace) -> Iterator[Telemetry | None]:
    if not (args.trace_log or args.langfuse or args.token_prices):
        yield None
        return
    prices = load_prices(args.token_prices) if args.token_prices else None
    backend = None
    if args.langfuse:
        from .langfuse import Langfuse, LangfuseSettings

        if settings := LangfuseSettings.from_environment():
            backend = Langfuse(settings)
    try:
        yield Telemetry(
            args.trace_log or Path("data/observability/traces.jsonl"),
            backend=backend,
            remote_requested=args.langfuse,
            sample_rate=args.trace_sample_rate,
            prices=prices,
        )
    finally:
        if backend is not None:
            backend.close()


def add_commands(commands: argparse._SubParsersAction) -> None:
    check = commands.add_parser(
        "trace-check", help="Read observations for a trace from Langfuse"
    )
    check.add_argument("trace_id")
    scores = commands.add_parser(
        "trace-scores", help="Attach RAGAS scores to their exact answer traces"
    )
    scores.add_argument("answer_run", type=Path)
    scores.add_argument("ragas_scores", type=Path)
    scores.add_argument("--wait-seconds", type=float, default=20)


def execute(args: argparse.Namespace) -> dict:
    from math import isfinite

    from .langfuse import Langfuse, LangfuseSettings

    settings = LangfuseSettings.from_environment()
    if settings is None:
        raise ValueError(
            "Set LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
        )
    client = Langfuse(settings)
    try:
        if args.command == "trace-check":
            observations = client.observations(args.trace_id)
            return {
                "trace_id": args.trace_id,
                "found": bool(observations),
                "observations": len(observations),
            }
        from .scores import ragas_scores

        if not isfinite(args.wait_seconds) or args.wait_seconds < 0:
            raise ValueError("Score read-back wait must be finite and nonnegative")
        batch = ragas_scores(args.answer_run, args.ragas_scores)
        trace_ids = dict.fromkeys(score["traceId"] for score in batch.scores)
        available = {
            trace_id for trace_id in trace_ids if client.observations(trace_id, limit=1)
        }
        scores = [score for score in batch.scores if score["traceId"] in available]
        client.post_scores(scores)
        verified = client.verify_scores(scores, wait_seconds=args.wait_seconds)
        return {
            "posted": len(scores),
            "read_back": len(verified),
            "missing_score": batch.missing_score,
            "missing_trace": batch.missing_trace,
            "trace_unavailable": len(batch.scores) - len(scores),
            "scores": [
                {
                    "score_id": score["id"],
                    "trace_id": score["traceId"],
                    "name": score["name"],
                    "read_back": score["id"] in verified,
                }
                for score in scores
            ],
        }
    finally:
        client.close()
