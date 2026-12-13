import json

import pytest

httpx = pytest.importorskip(
    "httpx", reason="install the rag extra for generation tests"
)
pytest.importorskip(
    "qdrant_client", reason="install the rag extra for generation tests"
)

from evaluation_driven_agentic_rag_system.generation.prompt import ANSWER_SCHEMA, Prompt
from evaluation_driven_agentic_rag_system.generation.providers import (
    GenerationConfig,
    GenerationError,
    OllamaGenerator,
    OpenAICompatibleGenerator,
)

PROMPT = Prompt('{"question":"test","evidence":[]}', (), 30)


def test_ollama_contract_and_usage():
    def server(request):
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["format"] == ANSWER_SCHEMA
        assert not body["stream"]
        assert body["options"] == {
            "temperature": 0.1,
            "num_predict": 16,
            "num_ctx": 512,
            "seed": 7,
        }
        assert body["messages"][1]["content"] == PROMPT.user
        return httpx.Response(
            200,
            json={
                "done": True,
                "message": {"content": "{}"},
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 2,
                "model": "actual-ollama",
            },
        )

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(server)
    ) as client:
        result = OllamaGenerator(client, "local").generate(
            PROMPT, GenerationConfig(0.1, 16, 512, 7)
        )
    assert (
        result.model,
        result.input_tokens,
        result.output_tokens,
        result.attempts,
    ) == (
        "actual-ollama",
        12,
        2,
        1,
    )


@pytest.mark.parametrize("compatibility", [False, True])
def test_openai_contract_and_compatibility(compatibility):
    def server(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fixture"
        body = json.loads(request.content)
        if compatibility:
            assert body["max_tokens"] == 192
            assert body["seed"] == 42
            assert body["response_format"] == {"type": "json_object"}
        else:
            assert body["max_completion_tokens"] == 192
            assert "seed" not in body
            assert body["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 14, "completion_tokens": 3},
            },
        )

    with httpx.Client(
        base_url="http://test/v1",
        headers={"Authorization": "Bearer fixture"},
        transport=httpx.MockTransport(server),
    ) as client:
        result = OpenAICompatibleGenerator(
            client,
            "test",
            json_object=compatibility,
            legacy_token_field=compatibility,
            send_seed=compatibility,
        ).generate(PROMPT, GenerationConfig())
    assert (result.input_tokens, result.output_tokens, result.finish_reason) == (
        14,
        3,
        "stop",
    )


def test_retries_transport_and_transient_status(monkeypatch):
    monkeypatch.setattr(
        "evaluation_driven_agentic_rag_system.generation.providers.sleep",
        lambda _: None,
    )
    attempts = []

    def server(request):
        attempts.append(request.extensions["timeout"]["read"])
        if len(attempts) == 1:
            raise httpx.ReadTimeout("synthetic")
        if len(attempts) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"done": True, "message": {"content": "{}"}})

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(server)
    ) as client:
        result = OllamaGenerator(client, "local", timeout=0.42, retries=2).generate(
            PROMPT, GenerationConfig()
        )
    assert result.attempts == 3 and attempts == [0.42] * 3
    assert result.input_tokens is None and result.output_tokens is None


@pytest.mark.parametrize(
    "code, retries, expected", [(401, 2, 1), (429, 1, 2), (200, 3, 1)]
)
def test_permanent_error_retry_exhaustion_and_invalid_json(
    code, retries, expected, monkeypatch
):
    monkeypatch.setattr(
        "evaluation_driven_agentic_rag_system.generation.providers.sleep",
        lambda _: None,
    )
    transport = httpx.MockTransport(
        lambda _: httpx.Response(code, text="sensitive payload")
    )
    with (
        httpx.Client(base_url="http://test", transport=transport) as client,
        pytest.raises(GenerationError) as exc,
    ):
        OpenAICompatibleGenerator(client, "test", retries=retries).generate(
            PROMPT, GenerationConfig()
        )
    assert exc.value.attempts == expected
    assert "sensitive payload" not in str(exc.value)


@pytest.mark.parametrize("provider_type", [OllamaGenerator, OpenAICompatibleGenerator])
def test_graph_provider_schema_uses_one_attempt_and_remaining_deadline(provider_type):
    attempts = []

    def server(request):
        attempts.append(request.extensions["timeout"]["read"])
        payload = json.loads(request.content)
        received = (
            payload["format"]
            if provider_type is OllamaGenerator
            else (payload["response_format"]["json_schema"]["schema"])
        )
        assert received == {
            "type": "object",
            "properties": {"route": {"type": "string"}},
        }
        return httpx.Response(503)

    with (
        httpx.Client(
            base_url="http://test", transport=httpx.MockTransport(server)
        ) as client,
        pytest.raises(GenerationError) as exc,
    ):
        provider_type(client, "test", retries=4, timeout=10).generate_structured(
            PROMPT,
            GenerationConfig(),
            schema={"type": "object", "properties": {"route": {"type": "string"}}},
            schema_name="retrieval_route",
            deadline_timeout=0.3,
        )
    assert exc.value.attempts == 1
    assert attempts == [0.3]
