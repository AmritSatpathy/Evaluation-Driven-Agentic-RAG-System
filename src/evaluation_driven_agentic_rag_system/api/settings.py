"""Process-level configuration for the local service."""

import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    database: Path = Path("data/corpus.sqlite")
    embeddings: Path = Path("data/bge-small")
    qdrant_url: str = "http://127.0.0.1:6333"
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:0.5b"
    namespace: str = "rag"
    concurrency: int = 2
    query_timeout: float = 30
    admin_timeout: float = 60
    dependency_timeout: int = 5
    admin_token: str = field(default="", repr=False)
    trace_log: Path | None = None

    def __post_init__(self) -> None:
        if (
            self.concurrency < 1
            or self.dependency_timeout < 1
            or any(
                not isfinite(limit) or limit <= 0
                for limit in (self.query_timeout, self.admin_timeout)
            )
            or not self.model.strip()
        ):
            raise ValueError("Serving requires positive limits and a configured model")

    @classmethod
    def from_environment(cls) -> "Settings":
        env = os.environ
        trace = env.get("RAG_SERVE_TRACE_LOG")
        return cls(
            database=Path(env.get("RAG_SERVE_DB", "data/corpus.sqlite")),
            embeddings=Path(env.get("RAG_SERVE_EMBEDDINGS", "data/bge-small")),
            qdrant_url=env.get("RAG_QDRANT_URL", "http://127.0.0.1:6333"),
            ollama_url=env.get("RAG_OLLAMA_URL", "http://127.0.0.1:11434"),
            model=env.get("RAG_SERVE_MODEL", "qwen2.5:0.5b"),
            namespace=env.get("RAG_SERVE_NAMESPACE", "rag"),
            concurrency=int(env.get("RAG_SERVE_CONCURRENCY", "2")),
            query_timeout=float(env.get("RAG_SERVE_QUERY_TIMEOUT", "30")),
            admin_timeout=float(env.get("RAG_SERVE_ADMIN_TIMEOUT", "60")),
            dependency_timeout=int(env.get("RAG_SERVE_DEPENDENCY_TIMEOUT", "5")),
            admin_token=env.get("RAG_ADMIN_TOKEN", ""),
            trace_log=Path(trace) if trace else None,
        )
