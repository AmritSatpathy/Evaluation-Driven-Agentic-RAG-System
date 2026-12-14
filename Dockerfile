FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.11-slim-bookworm

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable --extra serve \
    && mkdir -p /data && chown 1000:1000 /data

USER 1000:1000
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "evaluation_driven_agentic_rag_system.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--timeout-graceful-shutdown", "65", "--limit-concurrency", "32"]
