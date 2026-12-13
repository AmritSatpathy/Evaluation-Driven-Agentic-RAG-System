"""Configurable dense embeddings with a pinned, offline CPU adapter."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Distance(StrEnum):
    COSINE = "cosine"
    DOT = "dot"
    EUCLIDEAN = "euclidean"


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    model: str
    revision: str
    dimension: int
    distance: Distance
    normalized: bool
    query_prefix: str = ""
    implementation: str = ""

    def __post_init__(self) -> None:
        if self.dimension < 1 or not self.model.strip() or not self.revision.strip():
            raise ValueError(
                "Embedding name, revision and positive dimension are required"
            )
        object.__setattr__(self, "distance", Distance(self.distance))

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EmbeddingProvider(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def checked_vector(vector: Sequence[float], spec: EmbeddingSpec) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) != spec.dimension or not all(map(math.isfinite, values)):
        raise ValueError(f"Expected {spec.dimension} finite embedding values")
    norm = math.hypot(*values)
    if spec.normalized and not math.isclose(norm, 1.0, abs_tol=1e-5):
        raise ValueError("Embedding provider must return unit-length vectors")
    if spec.distance == Distance.COSINE and norm == 0:
        raise ValueError("Cosine search requires a nonzero embedding")
    return values


def model_files_digest(path: Path) -> str:
    if not path.is_dir():
        raise ValueError(f"Model directory does not exist: {path}")
    files = [
        file
        for file in sorted(path.rglob("*"))
        if file.is_file()
        and all(not part.startswith(".") for part in file.relative_to(path).parts)
    ]
    if not files:
        raise ValueError("Model directory contains no artifacts")
    checksums = {}
    for file in files:
        with file.open("rb") as handle:
            checksums[file.relative_to(path).as_posix()] = hashlib.file_digest(
                handle, "sha256"
            ).hexdigest()
    return hashlib.sha256(
        json.dumps(checksums, sort_keys=True).encode("utf-8")
    ).hexdigest()


class FastEmbedProvider:
    def __init__(
        self,
        model_dir: Path,
        *,
        model: str = DEFAULT_MODEL,
        revision: str = DEFAULT_MODEL_REVISION,
        batch_size: int = 16,
        threads: int = 2,
        query_prefix: str | None = None,
        distance: Distance = Distance.COSINE,
    ) -> None:
        from fastembed import TextEmbedding

        if batch_size < 1 or threads < 1:
            raise ValueError("Embedding batch size and thread count must be positive")
        self._batch_size = batch_size
        artifacts = model_files_digest(model_dir)
        dimension = TextEmbedding.get_embedding_size(model)
        prefix = (
            query_prefix
            if query_prefix is not None
            else (DEFAULT_QUERY_PREFIX if model == DEFAULT_MODEL else "")
        )
        self._spec = EmbeddingSpec(
            model=model,
            revision=revision,
            dimension=dimension,
            distance=distance,
            normalized=True,
            query_prefix=prefix,
            implementation=f"fastembed/{version('fastembed')} onnxruntime/{version('onnxruntime')} {artifacts}",
        )
        self._model = TextEmbedding(
            model_name=model,
            specific_model_path=str(model_dir.resolve()),
            local_files_only=True,
            providers=["CPUExecutionProvider"],
            threads=threads,
            lazy_load=True,
        )

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for vector in self._model.embed(texts, batch_size=self._batch_size):
            values = vector.tolist()
            norm = math.hypot(*values)
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Embedding model returned a zero or nonfinite vector")
            vectors.append(
                checked_vector([value / norm for value in values], self.spec)
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query must not be empty")
        return self.embed_documents([self.spec.query_prefix + text])[0]
