"""ASGI endpoints for local queries, event streams and document administration."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager, suppress
from functools import partial
from hmac import compare_digest
from time import monotonic
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..generation.baseline import AnswerStatus
from ..workflow.budget import BudgetLimit
from ..workflow.graph import WorkflowResult
from .runtime import Busy, Runtime
from .schemas import (
    DocumentInfo,
    DocumentInput,
    PublicCitation,
    QueryRequest,
    QueryResponse,
)
from .service import InvalidDocument, ServiceUnavailable, ServingEngine, open_engine
from .settings import Settings

T = TypeVar("T")
_QUERY_BODY_BYTES = 16 * 1024
_DOCUMENT_BODY_BYTES = 512 * 1024
_BEARER = HTTPBearer(auto_error=False)
_LOGGER = logging.getLogger(__name__)


class BodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        limit = (
            _DOCUMENT_BODY_BYTES
            if scope["path"] == "/v1/admin/documents"
            else _QUERY_BODY_BYTES
        )
        length = Headers(scope=scope).get("content-length")
        if length and length.isdecimal() and (len(length) > 16 or int(length) > limit):
            await JSONResponse({"detail": "body_too_large"}, status_code=413)(
                scope, receive, send
            )
            return
        size = 0

        async def bounded_receive() -> Message:
            nonlocal size
            message = await receive()
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > limit:
                    raise HTTPException(413, "body_too_large")
            return message

        await self.app(scope, bounded_receive, send)


def _admit(
    runtime: Runtime, operation: Callable[[], T], *, exclusive: bool = False
) -> asyncio.Future[T]:
    try:
        return runtime.submit(operation, exclusive=exclusive)
    except Busy:
        raise HTTPException(503, "busy", headers={"Retry-After": "1"}) from None


async def _wait(future: asyncio.Future[T], deadline: float) -> T:
    try:
        async with asyncio.timeout_at(deadline):
            return await asyncio.shield(future)
    except TimeoutError:
        raise HTTPException(504, "deadline_exceeded") from None
    except ServiceUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    except InvalidDocument:
        raise HTTPException(422, "invalid_document") from None
    except Exception as exc:  # noqa: BLE001 - keep adapter messages outside HTTP and logs
        _LOGGER.error("Worker failed (%s)", type(exc).__name__)
        raise HTTPException(500, "operation_failed") from None


async def _query_result(
    runtime: Runtime,
    work: asyncio.Future[WorkflowResult],
    deadline: float,
    started: float,
) -> QueryResponse:
    outcome = "error"
    try:
        result = await _wait(work, deadline)
        if result.budget_limit == BudgetLimit.DURATION:
            raise HTTPException(504, "deadline_exceeded")
        answer = result.answer
        if answer.status == AnswerStatus.ERROR:
            raise HTTPException(503, answer.reason or "query_unavailable")
        outcome = answer.status.value
        return QueryResponse(
            status=answer.status,
            answer=answer.answer,
            reason=answer.reason,
            citations=[
                PublicCitation.from_citation(citation) for citation in answer.citations
            ],
            usage=result.usage,
            telemetry=result.telemetry,
        )
    except HTTPException as exc:
        if exc.status_code == 504:
            outcome = "timeout"
        raise
    except asyncio.CancelledError:
        outcome = "disconnected"
        raise
    finally:
        runtime.observe_query(started, outcome)


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def create_app(
    settings: Settings | None = None,
    *,
    engine_factory: Callable[
        [Settings], AbstractContextManager[ServingEngine]
    ] = open_engine,
) -> FastAPI:
    settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with engine_factory(settings) as engine:
            runtime = Runtime(settings.concurrency)
            app.state.engine = engine
            app.state.runtime = runtime
            try:
                with suppress(ServiceUnavailable):
                    await runtime.submit(engine.sync, exclusive=True)
                yield
            finally:
                await runtime.close()

    app = FastAPI(title="Technical QA RAG", lifespan=lifespan)
    app.add_middleware(BodyLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse({"detail": "invalid_request"}, status_code=422)

    def require_admin(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER)],
    ) -> None:
        if (
            not settings.admin_token
            or credentials is None
            or not compare_digest(
                credentials.credentials.encode("utf-8"),
                settings.admin_token.encode("utf-8"),
            )
        ):
            raise HTTPException(
                401, "unauthorized", headers={"WWW-Authenticate": "Bearer"}
            )

    async def admin_work(
        request: Request, operation: Callable[[], T], *, exclusive: bool
    ) -> T:
        return await _wait(
            _admit(request.app.state.runtime, operation, exclusive=exclusive),
            asyncio.get_running_loop().time() + settings.admin_timeout,
        )

    @app.get("/healthz")
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready(request: Request) -> dict[str, str]:
        job = _admit(request.app.state.runtime, request.app.state.engine.ready)
        try:
            if await _wait(
                job, asyncio.get_running_loop().time() + settings.dependency_timeout
            ):
                return {"status": "ready"}
        except HTTPException:
            pass
        raise HTTPException(503, "not_ready")

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        return Response(
            generate_latest(request.app.state.runtime.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    def start_query(
        request: Request, body: QueryRequest
    ) -> tuple[Runtime, asyncio.Future[WorkflowResult], float, float]:
        runtime: Runtime = request.app.state.runtime
        started = monotonic()
        deadline = asyncio.get_running_loop().time() + settings.query_timeout
        job = _admit(runtime, partial(request.app.state.engine.query, body.query))
        return runtime, job, deadline, started

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(request: Request, body: QueryRequest) -> QueryResponse:
        return await _query_result(*start_query(request, body))

    @app.post("/v1/query/stream", response_class=StreamingResponse)
    async def stream(request: Request, body: QueryRequest) -> StreamingResponse:
        work = start_query(request, body)

        async def events() -> AsyncIterator[str]:
            yield _event("accepted", {})
            try:
                result = await _query_result(*work)
            except HTTPException as exc:
                yield _event("error", {"code": exc.detail, "status": exc.status_code})
            else:
                yield _event("result", result.model_dump(mode="json"))

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/admin/documents", dependencies=[Depends(require_admin)])
    async def documents(request: Request) -> list[DocumentInfo]:
        return await admin_work(
            request, request.app.state.engine.documents, exclusive=False
        )

    @app.post("/v1/admin/documents", dependencies=[Depends(require_admin)])
    async def upsert(request: Request, body: DocumentInput) -> dict:
        return await admin_work(
            request, partial(request.app.state.engine.upsert, body), exclusive=True
        )

    @app.delete(
        "/v1/admin/documents/{document_id}", dependencies=[Depends(require_admin)]
    )
    async def delete(request: Request, document_id: UUID) -> dict:
        return await admin_work(
            request,
            partial(request.app.state.engine.delete, document_id),
            exclusive=True,
        )

    @app.post("/v1/admin/index/sync", dependencies=[Depends(require_admin)])
    async def sync(request: Request) -> dict[str, int]:
        return await admin_work(request, request.app.state.engine.sync, exclusive=True)

    return app
