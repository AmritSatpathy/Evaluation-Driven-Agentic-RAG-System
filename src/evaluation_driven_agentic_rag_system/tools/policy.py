"""Local tool requests and outcomes shared by the graph and the MCP adapter."""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class ToolName(StrEnum):
    CALCULATE = "calculate"
    LOOKUP_SQLSTATE = "lookup_sqlstate"


class ToolStatus(StrEnum):
    OK = "ok"
    DENIED = "denied"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    NOT_FOUND = "not_found"
    OUTPUT_LIMIT = "output_limit"
    INVALID_OUTPUT = "invalid_output"


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool: ToolName | None
    status: ToolStatus
    elapsed_ms: float
    answer: str | None = None
    data: dict[str, str | float | None] | None = None
    source: str | None = None
    output_sha256: str | None = None
    output_bytes: int | None = None
    protocol_version: str | None = None


class ToolExecutor(Protocol):
    def execute(self, call: ToolCall, *, timeout_seconds: float) -> ToolResult: ...


def parse_tool_call(query: str) -> ToolCall | None:
    if match := re.fullmatch(r"calculate(?:[ \t]+([^\r\n]*))?", query, re.IGNORECASE):
        return ToolCall(ToolName.CALCULATE, {"expression": match[1] or ""})
    if match := re.fullmatch(
        r"lookup[ \t]+sqlstate(?:[ \t]+([^\r\n]*))?", query, re.IGNORECASE
    ):
        code = match[1] or ""
        return ToolCall(
            ToolName.LOOKUP_SQLSTATE, {"code": code.upper() if code.isascii() else code}
        )
    return None
