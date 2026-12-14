"""Langfuse v4 OTLP export and public score/observation endpoints."""

import json
import os
import re
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic, sleep
from urllib.parse import urlsplit

import httpx

_TRACE_ID = re.compile(r"[0-9a-f]{32}")


def valid_trace_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and _TRACE_ID.fullmatch(value) is not None
        and value != "0" * 32
    )


@dataclass(frozen=True, slots=True)
class LangfuseSettings:
    base_url: str
    public_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    timeout: float = 3.0

    def __post_init__(self) -> None:
        target = urlsplit(self.base_url)
        if (
            not target.hostname
            or target.username is not None
            or target.password is not None
            or target.query
            or target.fragment
            or not (
                target.scheme == "https"
                or (
                    target.scheme == "http"
                    and target.hostname in {"localhost", "127.0.0.1", "::1"}
                )
            )
        ):
            raise ValueError("Langfuse requires HTTPS or a loopback HTTP endpoint")
        if not self.public_key.strip() or not self.secret_key.strip():
            raise ValueError("Langfuse requires both project keys")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Langfuse timeout must be finite and positive")

    @classmethod
    def from_environment(cls, *, timeout: float = 3.0) -> "LangfuseSettings | None":
        url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
        public, secret = (
            os.getenv("LANGFUSE_PUBLIC_KEY"),
            os.getenv("LANGFUSE_SECRET_KEY"),
        )
        if not (url and public and secret):
            return None
        return cls(url, public, secret, timeout)


def _otel_attribute(key: str, value: str | float | bool) -> dict:
    if isinstance(value, bool):
        body = {"boolValue": value}
    elif isinstance(value, int):
        body = {"intValue": str(value)}
    elif isinstance(value, float):
        body = {"doubleValue": value}
    else:
        body = {"stringValue": value}
    return {"key": key, "value": body}


def otlp_payload(trace: dict) -> dict:
    """Encode the recorded times and hierarchy as standard OTLP JSON."""
    observations = []
    for item in trace["spans"]:
        source = item["attributes"]
        attributes = {
            "langfuse.observation.type": item["kind"],
            **{
                f"langfuse.observation.metadata.{key}": json.dumps(value)
                for key, value in source.items()
            },
        }
        if item["incomplete"]:
            attributes["langfuse.observation.metadata.incomplete"] = "true"
        if item["parent_id"] is None:
            attributes["langfuse.trace.name"] = item["name"]
            attributes["langfuse.trace.metadata.request_id"] = json.dumps(
                trace["request_id"]
            )
            attributes["langfuse.trace.metadata.cost"] = json.dumps(
                trace["cost"], separators=(",", ":")
            )
        if item["kind"] == "generation":
            if model := source.get("model"):
                attributes["langfuse.observation.model.name"] = model
            usage = {
                direction: source[f"{direction}_tokens"]
                for direction in ("input", "output")
                if f"{direction}_tokens" in source
            }
            if usage:
                attributes["langfuse.observation.usage_details"] = json.dumps(usage)
            # Explicit costs are USD estimates. Incomplete cost estimates stay
            # in trace metadata and never become an OTLP total.
            if item["cost_complete"] and item["estimated_api_cost_usd"] is not None:
                attributes["langfuse.observation.cost_details"] = json.dumps(
                    {"total": float(item["estimated_api_cost_usd"])}
                )
        data = {
            "traceId": trace["trace_id"],
            "spanId": item["id"],
            "name": item["name"],
            "kind": "SPAN_KIND_INTERNAL",
            "startTimeUnixNano": str(item["start_ns"]),
            "endTimeUnixNano": str(item["end_ns"]),
            "attributes": [
                _otel_attribute(key, value) for key, value in attributes.items()
            ],
            "status": {
                "code": "STATUS_CODE_ERROR"
                if source.get("status") == "error"
                else "STATUS_CODE_OK"
            },
        }
        if item["parent_id"] is not None:
            data["parentSpanId"] = item["parent_id"]
        observations.append(data)
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [_otel_attribute("service.name", "technical-qa-rag")]
                },
                "scopeSpans": [
                    {"scope": {"name": "technical-qa-rag"}, "spans": observations}
                ],
            }
        ]
    }


class Langfuse:
    def __init__(
        self,
        settings: LangfuseSettings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=settings.base_url.rstrip("/") + "/",
            auth=(settings.public_key, settings.secret_key),
            timeout=settings.timeout,
            trust_env=False,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def publish(self, trace: dict) -> str:
        response = self._http.post(
            "api/public/otel/v1/traces",
            json=otlp_payload(trace),
            headers={"x-langfuse-ingestion-version": "4"},
        )
        if not response.is_success or response.status_code == 207:
            return "failed"
        if response.content and int(
            response.json().get("partialSuccess", {}).get("rejectedSpans", 0)
        ):
            return "partial"
        return "accepted"

    def _read(self, path: str, **params) -> list[dict]:
        try:
            response = self._http.get(path, params=params)
            response.raise_for_status()
            records = response.json()["data"]
            if not isinstance(records, list) or any(
                not isinstance(row, dict) for row in records
            ):
                raise ValueError("Expected a list of records")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Langfuse read failed ({type(exc).__name__})") from None
        return records

    def observations(self, trace_id: str, *, limit: int = 100) -> list[dict]:
        if not valid_trace_id(trace_id):
            raise ValueError("Expected a nonzero 32-digit trace ID")
        records = self._read(
            "api/public/v2/observations",
            traceId=trace_id,
            fields="core,basic,usage",
            limit=limit,
        )
        return [item for item in records if item.get("traceId") == trace_id]

    def post_scores(self, scores: list[dict]) -> None:
        for offset in range(0, len(scores), 100):
            try:
                response = self._http.post(
                    "api/public/scores", json=scores[offset : offset + 100]
                )
                response.raise_for_status()
                if response.status_code == 207:
                    raise ValueError("Partial score write")
            except (httpx.HTTPError, ValueError) as exc:
                raise ValueError(
                    f"Langfuse score write failed ({type(exc).__name__})"
                ) from None

    def verify_scores(self, scores: list[dict], *, wait_seconds: float) -> set[str]:
        if not isfinite(wait_seconds) or wait_seconds < 0:
            raise ValueError("Score read-back wait must be finite and nonnegative")
        deadline = monotonic() + wait_seconds
        pending = {score["id"]: score for score in scores}
        verified: set[str] = set()
        while pending:
            for key, score in tuple(pending.items()):
                candidates = self._read(
                    "api/public/v3/scores", id=key, fields="core,subject", limit=1
                )
                if any(
                    row.get("id") == key
                    and row.get("subject") == {"kind": "trace", "id": score["traceId"]}
                    and row.get("dataType") == "NUMERIC"
                    and row.get("name") == score["name"]
                    and row.get("value") == score["value"]
                    for row in candidates
                ):
                    verified.add(key)
                    del pending[key]
                if monotonic() >= deadline and wait_seconds:
                    return verified
            remaining = deadline - monotonic()
            if not pending or remaining <= 0:
                break
            sleep(min(remaining, 0.5))
        return verified
