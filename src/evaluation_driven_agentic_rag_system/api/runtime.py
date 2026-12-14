"""Bound synchronous work on the HTTP process's event loop."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from typing import TypeVar

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

T = TypeVar("T")


class Busy(RuntimeError):
    pass


class Runtime:
    def __init__(self, concurrency: int) -> None:
        self._pool = ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="rag-api"
        )
        self._capacity = concurrency
        self._active: set[asyncio.Future] = set()
        self._writing = False
        self._draining = False
        self.registry = CollectorRegistry()
        self.inflight = Gauge(
            "rag_http_inflight", "Admitted worker operations", registry=self.registry
        )
        self.rejections = Counter(
            "rag_http_rejections",
            "Work refused by admission control",
            registry=self.registry,
        )
        self.queries = Counter(
            "rag_http_queries", "Query outcomes", ("outcome",), registry=self.registry
        )
        self.query_duration = Histogram(
            "rag_http_query_duration_seconds",
            "Time to a terminal query result",
            registry=self.registry,
        )

    def submit(
        self, operation: Callable[[], T], *, exclusive: bool = False
    ) -> asyncio.Future[T]:
        if (
            self._draining
            or self._writing
            or len(self._active) >= self._capacity
            or (exclusive and self._active)
        ):
            self.rejections.inc()
            raise Busy
        task = asyncio.get_running_loop().run_in_executor(self._pool, operation)
        self._active.add(task)
        self._writing = exclusive
        self.inflight.inc()

        def completed(done: asyncio.Future[T]) -> None:
            self._active.discard(done)
            if exclusive:
                self._writing = False
            self.inflight.dec()
            # A response can time out or disconnect while this worker still owns
            # the slot. Retrieve any exception even if its waiter has gone.
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)
        return task

    async def close(self) -> None:
        self._draining = True
        await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=True)

    def observe_query(self, started: float, outcome: str) -> None:
        self.queries.labels(outcome).inc()
        self.query_duration.observe(monotonic() - started)
