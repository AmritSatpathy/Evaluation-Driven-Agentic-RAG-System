import json
import os
import socket
from contextlib import contextmanager
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import pytest

pytest.importorskip("fastapi", reason="install the serve extra for HTTP service tests")

import httpx
import uvicorn
from test_api import ADMIN, stream_events
from test_dense_services import _asset, _serve

from evaluation_driven_agentic_rag_system.api.app import create_app
from evaluation_driven_agentic_rag_system.api.service import ServingEngine, open_engine
from evaluation_driven_agentic_rag_system.api.settings import Settings
from evaluation_driven_agentic_rag_system.cli import main
from evaluation_driven_agentic_rag_system.generation.providers import OllamaGenerator

pytestmark = pytest.mark.integration


@contextmanager
def _http_server(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False)
        )
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 15
            while thread.is_alive() and not server.started and monotonic() < deadline:
                sleep(0.03)
            assert server.started
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            assert not thread.is_alive(), "Uvicorn did not shut down"


def _fixture_ollama(request):
    if request.url.path == "/api/tags":
        return httpx.Response(200, json={"models": [{"name": "fixture:latest"}]})
    assert request.url.path == "/api/chat"
    body = json.loads(request.content)
    evidence = json.loads(body["messages"][-1]["content"])["evidence"][0]
    answer = {
        "status": "answered",
        "answer": evidence["text"],
        "citation_ids": [evidence["id"]],
    }
    return httpx.Response(
        200,
        json={
            "message": {"content": json.dumps(answer)},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 123,
            "eval_count": 10,
        },
    )


def test_uvicorn_admin_changes_propagate_to_real_qdrant(tmp_path, monkeypatch):
    binary = _asset("RAG_TEST_QDRANT_BINARY")
    embeddings = _asset("RAG_TEST_MODEL_DIR")
    with _serve(binary, tmp_path) as qdrant:
        settings = Settings(
            database=tmp_path / "catalog.sqlite",
            embeddings=embeddings,
            qdrant_url=qdrant.init_options["url"],
            model="fixture",
            admin_token="test-secret",
            trace_log=tmp_path / "traces.jsonl",
        )
        backend: ServingEngine

        @contextmanager
        def engine_factory(config):
            nonlocal backend
            with (
                open_engine(config) as actual,
                httpx.Client(
                    base_url="http://ollama.invalid",
                    transport=httpx.MockTransport(_fixture_ollama),
                ) as chat,
            ):
                actual.ollama = chat
                actual.graph.generator = OllamaGenerator(chat, config.model)
                backend = actual
                yield actual

        with _http_server(
            create_app(settings, engine_factory=engine_factory)
        ) as client:
            assert client.get("/readyz").json() == {"status": "ready"}
            admin_url = "/v1/admin/documents"
            body = {
                "key": "quartz",
                "version": "1",
                "title": "Quartz",
                "format": "text",
                "text": "The Quartz readiness probe uses GET /status.",
            }
            assert client.post(admin_url, json=body).status_code == 401
            assert (
                client.post(
                    admin_url, json={**body, "format": "pdf"}, headers=ADMIN
                ).status_code
                == 422
            )
            assert client.get(admin_url, headers=ADMIN).json() == []

            insert = client.post(admin_url, json=body, headers=ADMIN)
            insert.raise_for_status()
            inserted = insert.json()
            document_id = inserted["document"]["document_id"]
            assert inserted["status"] == "created" and inserted["point_count"] == 1
            assert client.get(admin_url, headers=ADMIN).json() == [inserted["document"]]
            duplicate = client.post(admin_url, json=body, headers=ADMIN).json()
            assert (
                duplicate["status"] == "unchanged"
                and duplicate["revision"] == inserted["revision"]
            )

            query = {"query": "Describe the Quartz readiness probe"}
            result = client.post("/v1/query", json=query).json()
            assert result["status"] == "answered" and "GET /status" in result["answer"]
            assert result["citations"][0]["document_id"] == document_id
            assert result["telemetry"]["trace_id"]

            original_sync = backend.index.sync

            def failed_sync(**kwargs):
                from evaluation_driven_agentic_rag_system.retrieval.dense import (
                    IndexNotReady,
                )

                raise IndexNotReady("fixture exercises recovery after SQLite commit")

            with monkeypatch.context() as patch:
                patch.setattr(backend.index, "sync", failed_sync)
                changed = client.post(
                    admin_url,
                    json={
                        **body,
                        "text": "The Quartz readiness probe uses GET /ready.",
                    },
                    headers=ADMIN,
                )
                assert changed.status_code == 503 and changed.json() == {
                    "detail": "index_sync_failed"
                }
                assert client.get("/readyz").status_code == 503
                assert client.post("/v1/query", json=query).status_code == 503
            assert backend.index.sync == original_sync
            repaired = client.post("/v1/admin/index/sync", headers=ADMIN)
            assert repaired.json()["revision"] == inserted["revision"] + 1
            events = stream_events(client.post("/v1/query/stream", json=query))
            status, payload = events[-1]
            assert status == "result" and "GET /ready" in payload["answer"]
            assert "GET /status" not in payload["answer"]
            assert payload["citations"][0]["document_id"] == document_id

            delete_url = f"{admin_url}/{document_id}"
            assert client.delete(delete_url).status_code == 401
            assert client.delete(delete_url, headers=ADMIN).json()["deleted"]
            assert not client.delete(delete_url, headers=ADMIN).json()["deleted"]
            assert client.get(admin_url, headers=ADMIN).json() == []
            empty = client.post("/v1/query", json=query).json()
            assert empty["status"] == "abstained" and empty["reason"] == "no_evidence"
    local_trace = settings.trace_log.read_text()
    assert "GET /ready" not in local_trace
    assert result["telemetry"]["trace_id"] in local_trace


def test_compose_http_and_cli_with_ollama(capsys, tmp_path):
    names = ("API_URL", "ADMIN_TOKEN", "DB", "QDRANT_URL", "OLLAMA_URL", "MODEL")
    env = {name: os.getenv(f"RAG_TEST_COMPOSE_{name}") for name in names}
    if not all(env.values()):
        pytest.skip("Configure the dedicated M11 Compose test endpoints and assets")
    embeddings = _asset("RAG_TEST_MODEL_DIR")
    credentials = {"Authorization": f"Bearer {env['ADMIN_TOKEN']}"}
    query = {"query": "Describe the Mercury readiness route"}
    with httpx.Client(base_url=env["API_URL"], trust_env=False, timeout=45) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}
        endpoint = "/v1/admin/documents"
        body = {
            "key": f"mercury-{uuid4().hex}",
            "version": "1",
            "title": "Mercury",
            "format": "text",
            "text": "The Mercury readiness route is GET /mercury-ready.",
        }
        assert client.post(endpoint, json=body).status_code == 401
        inserted = client.post(endpoint, headers=credentials, json=body)
        inserted.raise_for_status()
        document_id = inserted.json()["document"]["document_id"]

        def cli(command, *arguments):
            main(
                [
                    "--db",
                    env["DB"],
                    command,
                    "--model-dir",
                    str(embeddings),
                    "--qdrant-url",
                    env["QDRANT_URL"],
                    *arguments,
                ]
            )
            return json.loads(capsys.readouterr().out)

        def assert_terminal(result):
            assert result["status"] in {"answered", "abstained"}
            assert result["usage"]["reported_input_tokens"] > 0
            assert result["usage"]["reported_output_tokens"] > 0
            if result["status"] == "answered":
                assert result["answer"]
                assert result["citations"][0]["document_id"] == document_id
                assert "/mercury-ready" in result["citations"][0]["excerpt"]
            else:
                assert result["answer"] is None and result["reason"]
                assert result["citations"] == []

        try:
            hits = cli("retrieval-search", "--exact", query["query"])
            assert any(hit["chunk"]["document_id"] == document_id for hit in hits)
            answer = client.post("/v1/query", json=query)
            answer.raise_for_status()
            result = answer.json()
            assert_terminal(result)
            with client.stream("POST", "/v1/query/stream", json=query) as response:
                response.raise_for_status()
                records = response.iter_lines()
                assert next(records) == "event: accepted"
                assert next(records) == "data: {}"
                assert next(records) == ""
                assert next(records) == "event: result"
                terminal = json.loads(next(records).removeprefix("data: "))
                assert_terminal(terminal)
            cli_answer = cli(
                "agent",
                "--provider",
                "ollama",
                "--generation-url",
                env["OLLAMA_URL"],
                "--generation-model",
                env["MODEL"],
                query["query"],
            )
            assert cli_answer["usage"]["reported_input_tokens"] > 0
            assert "rag_http_queries_total" in client.get("/metrics").text
        finally:
            removed = client.delete(f"{endpoint}/{document_id}", headers=credentials)
            removed.raise_for_status()
            assert removed.json()["deleted"]

        def usage(outcome):
            counters = outcome["usage"]
            return {
                key: counters[key]
                for key in (
                    "reported_input_tokens",
                    "reported_output_tokens",
                    "elapsed_ms",
                )
            }

        (tmp_path / "compose-smoke.json").write_text(
            json.dumps(
                {
                    "health": "ok",
                    "readiness": "ready",
                    "admin": {
                        "unauthenticated_status": 401,
                        "ingest_status": inserted.json()["status"],
                        "indexed_points": inserted.json()["point_count"],
                        "delete_acknowledged": removed.json()["deleted"],
                    },
                    "sync_query": {
                        "status": result["status"],
                        "reason": result["reason"],
                        **usage(result),
                    },
                    "stream_query": {
                        "events": ["accepted", "result"],
                        "status": terminal["status"],
                        **usage(terminal),
                    },
                    "cli": {
                        "admin_document_retrieved": True,
                        "answer_status": cli_answer["answer"]["status"],
                        **usage(cli_answer),
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
