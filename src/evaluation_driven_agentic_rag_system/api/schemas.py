"""Request validation and public response fields."""

from contextlib import suppress
from typing import Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..generation.baseline import AnswerReason, AnswerStatus
from ..generation.prompt import Citation
from ..observability.tracing import TraceReference
from ..workflow.budget import BudgetUsage

MAX_QUERY_BYTES = 2048
MAX_DOCUMENT_BYTES = 256 * 1024


def _text(value: str, maximum: int) -> str:
    if not value.strip() or len(value.encode("utf-8")) > maximum:
        raise ValueError("Expected nonempty UTF-8 text within the byte limit")
    return value


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(max_length=MAX_QUERY_BYTES)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _text(value, MAX_QUERY_BYTES).strip()


class DocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    version: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=160)
    domain: str | None = Field(default=None, min_length=1, max_length=80)
    format: Literal["markdown", "text"] = "markdown"
    text: str = Field(max_length=MAX_DOCUMENT_BYTES)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return _text(value, MAX_DOCUMENT_BYTES)

    @field_validator("title", "version", "domain")
    @classmethod
    def validate_label(cls, value: str | None) -> str | None:
        return _text(value, 640).strip() if value is not None else None


class DocumentInfo(BaseModel):
    document_id: UUID
    title: str
    version: str
    domain: str | None


class PublicCitation(BaseModel):
    citation_id: str
    document_id: str
    source_url: str | None
    title: str
    version: str
    heading: str | None
    page: int | None
    excerpt: str

    @classmethod
    def from_citation(cls, citation: Citation) -> "PublicCitation":
        source_url = None
        if citation.source.startswith("https://"):
            with suppress(ValueError):
                source = urlsplit(citation.source)
                if (
                    source.hostname
                    and source.username is None
                    and source.password is None
                ):
                    source_url = urlunsplit(
                        (source.scheme, source.netloc, source.path, "", "")
                    )
        return cls(
            citation_id=citation.citation_id,
            document_id=citation.document_id,
            source_url=source_url,
            title=citation.title,
            version=citation.version,
            heading=citation.heading,
            page=citation.page,
            excerpt=citation.excerpt,
        )


class QueryResponse(BaseModel):
    status: AnswerStatus
    answer: str | None
    reason: AnswerReason | None
    citations: list[PublicCitation]
    usage: BudgetUsage
    telemetry: TraceReference | None = None
