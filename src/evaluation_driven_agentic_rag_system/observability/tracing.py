"""Request-scoped, content-free telemetry shared by local and remote sinks."""

import json
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from math import isfinite
from pathlib import Path
from secrets import token_hex
from threading import Lock
from time import monotonic_ns, time_ns
from typing import Protocol
from uuid import uuid4

from .pricing import TokenPrice

Attribute = str | int | float | bool
_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/@+\-]{0,119}")
_CREDENTIAL = re.compile(
    r"(?:sk-|gh[pousr]_|github_pat_|akia[a-z0-9]{16}|asia[a-z0-9]{16})", re.IGNORECASE
)
_LABEL_FIELDS = frozenset(
    {
        "model",
        "prompt_version",
        "schema",
        "status",
        "reason",
        "route",
        "routing",
        "fallback",
        "retrieval_mode",
        "rerank_status",
        "budget_limit",
        "tool_status",
        "error_type",
        "billing",
        "price_date",
        "tool_name",
    }
)
_NUMERIC_FIELDS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "input_tokens_charged",
        "output_tokens_reserved",
        "model_calls",
        "retrieval_calls",
        "tool_calls",
        "attempts",
        "retrieved_chunks",
        "reranked_chunks",
        "context_chunks",
        "filtered_chunks",
        "citation_count",
        "steps",
        "prompt_bytes",
        "output_token_limit",
        "evidence_sufficient",
        "used_fallback",
        "tool_output_bytes",
    }
)


def _attributes(values: Mapping[str, object]) -> dict[str, Attribute]:
    """Admit only named counters, booleans and vetted identifier fields."""
    attributes: dict[str, Attribute] = {}
    for key, value in values.items():
        if key in _LABEL_FIELDS and isinstance(value, str):
            attributes[key] = (
                value
                if _LABEL.fullmatch(value)
                and "://" not in value
                and not _CREDENTIAL.search(value)
                else "redacted"
            )
        elif key in _NUMERIC_FIELDS and type(value) in (bool, int, float):
            if isinstance(value, float) and not isfinite(value):
                continue
            if type(value) is int and not -(2**63) <= value < 2**63:
                continue
            attributes[key] = value
    return attributes


@dataclass(frozen=True, slots=True)
class TraceReference:
    request_id: str
    trace_id: str


@dataclass(slots=True)
class Span:
    id: str
    parent_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int | None = None
    attributes: dict[str, Attribute] = field(default_factory=dict)
    cost_usd: Decimal | None = None
    cost_complete: bool = False

    def note(self, **values: object) -> None:
        self.attributes.update(_attributes(values))


class RemoteSink(Protocol):
    def publish(self, trace: dict) -> str: ...


class Recorder:
    def __init__(self, operation: str, prices: Mapping[str, TokenPrice]) -> None:
        self.reference = TraceReference(str(uuid4()), uuid4().hex)
        self.prices = prices
        self._wall_start = time_ns()
        self._mono_start = monotonic_ns()
        self._lock = Lock()
        self.root = Span(
            token_hex(8),
            None,
            operation,
            "agent" if operation == "agent" else "chain",
            self._wall_start,
        )
        self.spans = [self.root]

    def now(self) -> int:
        return self._wall_start + monotonic_ns() - self._mono_start

    def begin(self, parent: Span, name: str, kind: str) -> Span:
        item = Span(token_hex(8), parent.id, name, kind, self.now())
        with self._lock:
            self.spans.append(item)
        return item

    def snapshot(self) -> dict:
        end = self.now()
        with self._lock:
            self.root.end_ns = end
            spans = [
                {
                    "id": item.id,
                    "parent_id": item.parent_id,
                    "name": item.name,
                    "kind": item.kind,
                    "start_ns": item.start_ns,
                    "end_ns": min(item.end_ns or end, end),
                    "incomplete": item.end_ns is None,
                    "attributes": dict(item.attributes),
                    "estimated_api_cost_usd": str(item.cost_usd)
                    if item.cost_usd is not None
                    else None,
                    "cost_complete": item.cost_complete,
                }
                for item in self.spans
                if item.start_ns <= end
            ]
        calls = [item for item in spans if item["kind"] == "generation"]
        priced = [
            Decimal(item["estimated_api_cost_usd"])
            for item in calls
            if item["estimated_api_cost_usd"] is not None
        ]
        complete = all(item["cost_complete"] for item in calls)
        subtotal = sum(priced, Decimal(0))
        return {
            "schema_version": 1,
            "event": "rag_request",
            **asdict(self.reference),
            "duration_ms": (end - self.root.start_ns) / 1_000_000,
            "path": [
                item["name"] for item in spans if item["parent_id"] == self.root.id
            ],
            "attributes": dict(self.root.attributes),
            "spans": spans,
            "cost": {
                "currency": "USD",
                "estimated_api_cost_usd": str(subtotal) if complete else None,
                "known_subtotal_usd": str(subtotal),
                "priced_calls": len(priced),
                "unpriced_calls": len(calls) - len(priced),
                "actual_api_charge_usd": None,
            },
        }


_ACTIVE: ContextVar[tuple[Recorder, Span] | None] = ContextVar(
    "rag_telemetry", default=None
)


def tracing_active() -> bool:
    return _ACTIVE.get() is not None


@contextmanager
def span(name: str, *, kind: str = "span") -> Iterator[Span | None]:
    active = _ACTIVE.get()
    if active is None:
        yield None
        return
    recorder, parent = active
    item = recorder.begin(parent, name, kind)
    token = _ACTIVE.set((recorder, item))
    try:
        yield item
    except BaseException as exc:
        item.note(status="error", error_type=type(exc).__name__)
        raise
    finally:
        item.end_ns = recorder.now()
        _ACTIVE.reset(token)


def model_usage(
    item: Span | None,
    *,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    attempts: int,
    success: bool,
) -> None:
    active = _ACTIVE.get()
    if item is None or active is None:
        return
    recorder, _ = active
    # Accept integer usage values only. Provider strings and negative counts are
    # ineligible for accounting even when they reach a custom adapter.
    input_tokens = (
        input_tokens if type(input_tokens) is int and input_tokens >= 0 else None
    )
    output_tokens = (
        output_tokens if type(output_tokens) is int and output_tokens >= 0 else None
    )
    item.note(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        attempts=attempts,
    )
    if price := recorder.prices.get(model):
        item.note(billing=price.billing, price_date=price.effective_on.isoformat())
        if price.billing == "hosted":
            item.attributes["input_rate_usd_per_million"] = str(price.input_per_million)
            item.attributes["output_rate_usd_per_million"] = str(
                price.output_per_million
            )
        if success or price.billing == "local":
            item.cost_usd = price.estimate(input_tokens, output_tokens)
            item.cost_complete = item.cost_usd is not None and (
                attempts == 1 or price.billing == "local"
            )


class Telemetry:
    def __init__(
        self,
        log_path: Path,
        *,
        prices: Mapping[str, TokenPrice] | None = None,
        backend: RemoteSink | None = None,
        sample_rate: float = 1.0,
        remote_requested: bool = False,
    ) -> None:
        if not 0 <= sample_rate <= 1:
            raise ValueError("Trace sample rate must be between zero and one")
        self.log_path = log_path
        self.prices = prices or {}
        self.backend = backend
        self.sample_rate = sample_rate
        self.remote_requested = remote_requested
        self._write_lock = Lock()

    @contextmanager
    def request(self, operation: str) -> Iterator[Recorder]:
        recorder = Recorder(operation, self.prices)
        token = _ACTIVE.set((recorder, recorder.root))
        try:
            yield recorder
        except BaseException as exc:
            recorder.root.note(status="error", error_type=type(exc).__name__)
            raise
        finally:
            _ACTIVE.reset(token)
            self._publish(recorder.snapshot())

    def _publish(self, record: dict) -> None:
        status = "unconfigured" if self.remote_requested else "disabled"
        if self.backend is not None:
            sampled = int(record["trace_id"][:16], 16) < int(
                self.sample_rate * (1 << 64)
            )
            if sampled:
                try:
                    status = self.backend.publish(record)
                except Exception:  # noqa: BLE001 - telemetry must not mask the query outcome
                    status = "failed"
            else:
                status = "sampled_out"
        record["remote_status"] = status
        try:
            with self._write_lock:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as output:
                    output.write(
                        json.dumps(record, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
        except OSError:
            print(
                json.dumps(
                    {"event": "trace_log_unavailable", "trace_id": record["trace_id"]}
                ),
                file=sys.stderr,
            )
