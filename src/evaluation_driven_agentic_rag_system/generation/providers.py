"""Deterministic fixture and non-streaming chat provider adapters."""

import json
from dataclasses import dataclass
from math import isfinite
from time import sleep
from typing import Protocol

import httpx

from .grounding import (
    DRAFT_SCHEMA_NAME,
    JUDGE_SCHEMA_NAME,
    MAX_CLAIM_BYTES,
    RELEVANCE_MIN,
    relevance_score,
    sentences,
)
from .prompt import ANSWER_SCHEMA, Prompt

_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.0
    max_output_tokens: int = 192
    context_window: int = 4096
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            not 0 <= self.temperature <= 2
            or not 1 <= self.max_output_tokens < self.context_window
        ):
            raise ValueError(
                "Require 0 <= temperature <= 2 and 1 <= output tokens < context window"
            )


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    attempts: int = 1


class GenerationError(RuntimeError):
    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class Generator(Protocol):
    @property
    def model_id(self) -> str: ...

    def generate(
        self, prompt: Prompt, config: GenerationConfig
    ) -> GenerationResult: ...


class StructuredGenerator(Protocol):
    @property
    def model_id(self) -> str: ...

    def generate_structured(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        *,
        schema: dict,
        schema_name: str,
        deadline_timeout: float | None = None,
    ) -> GenerationResult: ...


class MockGenerator:
    model_id = "mock-extractive-v1"

    def generate(self, prompt: Prompt, config: GenerationConfig) -> GenerationResult:
        first = prompt.evidence[0] if prompt.evidence else None
        payload = {
            "status": "answered" if first else "insufficient_evidence",
            "answer": first.excerpt.strip().splitlines()[0] if first else "",
            "citation_ids": [first.citation_id] if first else [],
        }
        return GenerationResult(
            json.dumps(payload), self.model_id, finish_reason="stop"
        )

    def generate_structured(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        *,
        schema: dict,
        schema_name: str,
        deadline_timeout: float | None = None,
    ) -> GenerationResult:
        if schema_name == "baseline_answer":
            return self.generate(prompt, config)
        if schema_name == DRAFT_SCHEMA_NAME:
            question = json.loads(prompt.user)["question"]
            ranked = [
                (relevance_score(question, sentence), citation.citation_id, sentence)
                for citation in prompt.evidence
                for sentence in sentences(citation.excerpt)
                if len(sentence.encode()) <= MAX_CLAIM_BYTES
            ]
            best = max(ranked, key=lambda entry: entry[0], default=None)
            claims = (
                [] if best is None else [{"text": best[2], "citation_ids": [best[1]]}]
            )
            payload = {
                "status": "answered" if claims else "insufficient_evidence",
                "claims": claims,
            }
        elif schema_name == JUDGE_SCHEMA_NAME:
            draft = json.loads(prompt.user)
            excerpts = {c.citation_id: sentences(c.excerpt) for c in prompt.evidence}
            verdicts = [
                "supported"
                if all(claim["text"] in excerpts[key] for key in claim["citation_ids"])
                else "unsupported"
                for claim in draft["claims"]
            ]
            text = " ".join(claim["text"] for claim in draft["claims"])
            payload = {
                "complete": relevance_score(draft["question"], text) >= RELEVANCE_MIN,
                "verdicts": verdicts,
            }
        else:
            raise GenerationError("Fixture generator does not support this schema", 1)
        return GenerationResult(
            json.dumps(payload), self.model_id, finish_reason="stop"
        )


def _messages(prompt: Prompt) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompt.system},
        {"role": "user", "content": prompt.user},
    ]


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class _HTTPChat:
    def __init__(
        self,
        client: httpx.Client,
        model: str,
        *,
        timeout: float = 60.0,
        retries: int = 1,
    ) -> None:
        if not model.strip() or not isfinite(timeout) or timeout <= 0 or retries < 0:
            raise ValueError(
                "Model, positive finite timeout, and nonnegative retries required"
            )
        self.model_id = model
        self._client = client
        self._timeout = timeout
        self._retries = retries

    def _post(
        self,
        path: str,
        payload: dict,
        deadline_timeout: float | None = None,
    ) -> tuple[dict, int]:
        retries = self._retries if deadline_timeout is None else 0
        timeout = (
            self._timeout
            if deadline_timeout is None
            else min(self._timeout, deadline_timeout)
        )
        for attempt in range(1, retries + 2):
            try:
                response = self._client.post(path, json=payload, timeout=timeout)
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ) as exc:
                error = f"Generation transport failure ({type(exc).__name__})"
            else:
                if response.is_success:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise GenerationError(
                            "Generation API returned malformed JSON", attempt
                        ) from exc
                    if not isinstance(data, dict):
                        raise GenerationError(
                            "Generation API returned malformed JSON", attempt
                        )
                    return data, attempt
                error = f"Generation API returned HTTP {response.status_code}"
                if response.status_code not in _RETRY_STATUSES:
                    raise GenerationError(error, attempt)
            if attempt > retries:
                raise GenerationError(error, attempt)
            sleep(min(0.2 * 2 ** min(attempt - 1, 4), 2.0))
        raise AssertionError("Retry loop did not execute")


class OllamaGenerator(_HTTPChat):
    def generate(self, prompt: Prompt, config: GenerationConfig) -> GenerationResult:
        return self.generate_structured(
            prompt, config, schema=ANSWER_SCHEMA, schema_name="baseline_answer"
        )

    def generate_structured(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        *,
        schema: dict,
        schema_name: str,
        deadline_timeout: float | None = None,
    ) -> GenerationResult:
        data, attempts = self._post(
            "api/chat",
            {
                "model": self.model_id,
                "messages": _messages(prompt),
                "stream": False,
                "format": schema,
                "options": {
                    "temperature": config.temperature,
                    "num_predict": config.max_output_tokens,
                    "num_ctx": config.context_window,
                    "seed": config.seed,
                },
            },
            deadline_timeout,
        )
        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or data.get("done") is not True:
            raise GenerationError("Invalid Ollama chat response", attempts)
        return GenerationResult(
            text,
            data.get("model") or self.model_id,
            _count(data.get("prompt_eval_count")),
            _count(data.get("eval_count")),
            data.get("done_reason"),
            attempts,
        )


class OpenAICompatibleGenerator(_HTTPChat):
    def __init__(
        self,
        client: httpx.Client,
        model: str,
        *,
        timeout: float = 60.0,
        retries: int = 1,
        json_object: bool = False,
        legacy_token_field: bool = False,
        send_seed: bool = False,
    ) -> None:
        super().__init__(client, model, timeout=timeout, retries=retries)
        self._json_object = json_object
        self._legacy_token_field = legacy_token_field
        self._send_seed = send_seed

    def generate(self, prompt: Prompt, config: GenerationConfig) -> GenerationResult:
        return self.generate_structured(
            prompt, config, schema=ANSWER_SCHEMA, schema_name="baseline_answer"
        )

    def generate_structured(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        *,
        schema: dict,
        schema_name: str,
        deadline_timeout: float | None = None,
    ) -> GenerationResult:
        response_format = (
            {"type": "json_object"}
            if self._json_object
            else {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }
        )
        token_field = (
            "max_tokens" if self._legacy_token_field else "max_completion_tokens"
        )
        request = {
            "model": self.model_id,
            "messages": _messages(prompt),
            "stream": False,
            "temperature": config.temperature,
            token_field: config.max_output_tokens,
            "response_format": response_format,
        }
        if self._send_seed:
            request["seed"] = config.seed
        data, attempts = self._post("chat/completions", request, deadline_timeout)
        try:
            choice = data["choices"][0]
            message = choice["message"]
            text = message["content"]
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise GenerationError(
                "Invalid OpenAI-compatible chat response", attempts
            ) from exc
        if not isinstance(text, str):
            raise GenerationError("OpenAI-compatible chat returned no text", attempts)
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return GenerationResult(
            text,
            data.get("model") or self.model_id,
            _count(usage.get("prompt_tokens")),
            _count(usage.get("completion_tokens")),
            finish,
            attempts,
        )
