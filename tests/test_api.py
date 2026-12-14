import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import monotonic, sleep

import pytest

pytest.importorskip("fastapi", reason="install the serve extra for HTTP tests")

from fastapi.testclient import TestClient
from test_workflow import Provider, Retriever

from evaluation_driven_agentic_rag_system.api.app import create_app
from evaluation_driven_agentic_rag_system.api.runtime import Busy, Runtime
from evaluation_driven_agentic_rag_system.api.schemas import PublicCitation
from evaluation_driven_agentic_rag_system.api.service import ServiceUnavailable
from evaluation_driven_agentic_rag_system.api.settings import Settings
from evaluation_driven_agentic_rag_system.workflow.graph import AgenticRAG

ADMIN = {"Authorization": "Bearer test-secret"}


class Engine:
    def __init__(self):
        self.graph = AgenticRAG(Retriever(), Provider())
        self.entered = Event()
        self.release = Event()
        self.closed = Event()
        self.stall = False
        self.has_index = True

    def sync(self):
        if not self.has_index:
            raise ServiceUnavailable("index_sync_failed")
        return {"revision": 0, "point_count": 0}

    def query(self, text):
        if self.stall:
            self.entered.set()
            assert self.release.wait(5)
        return self.graph.invoke(text)

    def ready(self):
        return self.has_index

    def documents(self):
        return []


@pytest.fixture
def serving():
    engine = Engine()

    @contextmanager
    def factory(settings):
        try:
            yield engine
        finally:
            engine.graph.close(wait=True)
            engine.closed.set()

    def app(**options):
        return create_app(
            Settings(admin_token="test-secret", **options), engine_factory=factory
        )

    try:
        yield engine, app
    finally:
        engine.release.set()
        engine.graph.close(wait=True)


def stream_events(response):
    return [
        (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: ")))
        for event in response.text.strip().split("\n\n")
        if (lines := event.splitlines())
    ]


def test_health_readiness_metrics_auth_and_query_stream(serving):
    engine, app = serving
    engine.has_index = False  # Startup stays live so the operator can repair Qdrant.
    with TestClient(app()) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/admin/index/sync", headers=ADMIN).json() == {
            "detail": "index_sync_failed"
        }
        engine.has_index = True
        assert client.get("/readyz").json() == {"status": "ready"}
        assert client.get("/v1/admin/documents").status_code == 401
        assert (
            client.get(
                "/v1/admin/documents", headers={"Authorization": "Bearer incorrect"}
            ).status_code
            == 401
        )
        assert client.get("/v1/admin/documents", headers=ADMIN).json() == []
        body = {"query": "Describe transaction isolation"}
        answer = client.post("/v1/query", json=body)
        assert answer.status_code == 200
        assert answer.json()["answer"] == "A statement snapshot."
        assert answer.json()["citations"][0]["source_url"] is None
        stream = client.post("/v1/query/stream", json=body)
        assert stream.headers["content-type"].startswith("text/event-stream")
        events = stream_events(stream)
        assert [event for event, _ in events] == ["accepted", "result"]
        terminal = events[-1][1]
        assert terminal["status"] == "answered"
        assert terminal["citations"] == answer.json()["citations"]
        assert terminal["usage"]["reported_input_tokens"] == 50
        stats = client.get("/metrics").text
        assert 'rag_http_queries_total{outcome="answered"} 2.0' in stats
        assert "rag_http_inflight 0.0" in stats
    assert engine.closed.is_set()


@pytest.mark.parametrize("path", ["/v1/query", "/v1/query/stream"])
def test_timeout_and_overload_retain_slot_until_worker_finishes(serving, path):
    engine, app = serving
    engine.stall = True
    with TestClient(app(concurrency=1, query_timeout=0.1)) as client:
        try:
            response = client.post(
                path, json={"query": "Describe transaction isolation"}
            )
            assert engine.entered.is_set()
            if path.endswith("/stream"):
                assert stream_events(response) == [
                    ("accepted", {}),
                    ("error", {"code": "deadline_exceeded", "status": 504}),
                ]
            else:
                assert response.status_code == 504
                assert response.json() == {"detail": "deadline_exceeded"}
            rejected = client.post("/v1/query", json={"query": "A different request"})
            assert (
                rejected.status_code == 503 and rejected.headers["retry-after"] == "1"
            )
            admin = client.post("/v1/admin/index/sync", headers=ADMIN)
            assert admin.status_code == 503
            assert client.get("/healthz").status_code == 200
            stats = client.get("/metrics").text
            assert 'rag_http_queries_total{outcome="timeout"} 1.0' in stats
            assert "rag_http_inflight 1.0" in stats
        finally:
            engine.release.set()
    assert engine.closed.is_set()


def test_admin_does_not_interleave_with_queries_and_shutdown_drains():
    async def exercise():
        runtime = Runtime(2)
        entered, release = Event(), Event()

        def mutate():
            entered.set()
            assert release.wait(5)
            return "finished"

        write = runtime.submit(mutate, exclusive=True)
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            with pytest.raises(Busy):
                runtime.submit(lambda: "query")
            closing = asyncio.create_task(runtime.close())
            await asyncio.sleep(0)
            assert not closing.done()
            release.set()
            await closing
            assert await write == "finished"
            with pytest.raises(Busy):
                runtime.submit(lambda: "other")
        finally:
            release.set()
            await runtime.close()

    asyncio.run(exercise())


def test_concurrent_queries_share_the_configured_limit(serving):
    engine, app = serving
    engine.stall = True
    with (
        TestClient(app(concurrency=2, query_timeout=3)) as client,
        ThreadPoolExecutor() as pool,
    ):
        body = {"query": "Describe transaction isolation"}
        try:
            first = pool.submit(client.post, "/v1/query", json=body)
            assert engine.entered.wait(2)
            second = pool.submit(client.post, "/v1/query", json=body)

            deadline = monotonic() + 2
            while "rag_http_inflight 2.0" not in client.get("/metrics").text:
                assert monotonic() < deadline
                sleep(0.01)
            assert client.post("/v1/query", json=body).status_code == 503
        finally:
            engine.release.set()
        assert first.result().status_code == second.result().status_code == 200


def test_invalid_and_oversize_bodies_do_not_echo_content(serving):
    _, app = serving
    with TestClient(app()) as client:
        for body in (
            {"query": "  "},
            {"query": "😀" * 600},
            {"query": "valid", "PRIVATE": "unsupported"},
        ):
            response = client.post("/v1/query", json=body)
            assert response.status_code == 422
            assert response.json() == {"detail": "invalid_request"}
        over = client.post("/v1/query", content=b"x" * 17000)
        assert over.status_code == 413

        def chunks():
            yield b'{"query":"'
            yield b"x" * 9000
            yield b"x" * 9000
            yield b'"}'

        chunked = client.post(
            "/v1/query", content=chunks(), headers={"Content-Type": "application/json"}
        )
        assert chunked.status_code == 413
        assert (
            client.delete("/v1/admin/documents/nope", headers=ADMIN).status_code == 422
        )


def test_only_approved_https_citation_locations_are_public(serving):
    from dataclasses import replace

    engine, _ = serving
    citation = engine.query("Describe transaction isolation").answer.citations[0]
    assert (
        PublicCitation.from_citation(
            replace(citation, source="/private/memo.txt")
        ).source_url
        is None
    )
    public = PublicCitation.from_citation(
        replace(citation, source="https://example.org/guide?private=1#anchor")
    )
    assert public.source_url == "https://example.org/guide"
    for invalid in ("https://@example.org/guide", "https://[invalid/guide"):
        assert (
            PublicCitation.from_citation(replace(citation, source=invalid)).source_url
            is None
        )
