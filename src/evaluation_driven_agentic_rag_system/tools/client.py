"""Allowlisted calls to the bundled MCP server and bounded response parsing."""

import json
import os
import sys
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from time import monotonic
from typing import TextIO

import anyio
from mcp import Client, MCPError, StdioServerParameters, stdio_client, types
from pydantic import ValidationError

from .contracts import (
    SERVER_NAME,
    CalculateInput,
    CalculateOutput,
    LookupInput,
    LookupOutput,
)
from .policy import ToolCall, ToolName, ToolResult, ToolStatus

_INPUT = {
    ToolName.CALCULATE: CalculateInput,
    ToolName.LOOKUP_SQLSTATE: LookupInput,
}
_OUTPUT_SCHEMAS = {
    ToolName.CALCULATE: CalculateOutput.model_json_schema(),
    ToolName.LOOKUP_SQLSTATE: LookupOutput.model_json_schema(),
}
_ORIGIN = {
    ToolName.CALCULATE: f"mcp://{SERVER_NAME}/calculator/v1",
    ToolName.LOOKUP_SQLSTATE: f"mcp://{SERVER_NAME}/postgresql-17-sqlstate/v1",
}


def local_server() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-I", "-m", "evaluation_driven_agentic_rag_system.tools.server"],
    )


class McpToolClient:
    def __init__(
        self,
        *,
        server: StdioServerParameters | None = None,
        timeout_seconds: float = 5.0,
        max_output_bytes: int = 2048,
    ) -> None:
        if (
            not isfinite(timeout_seconds)
            or timeout_seconds <= 0
            or max_output_bytes < 1
        ):
            raise ValueError("MCP timeout and output limit must be positive and finite")
        self.server = server if server is not None else local_server()
        self.bundled_server = server is None
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes

    def execute(self, call: ToolCall, *, timeout_seconds: float) -> ToolResult:
        started = monotonic()
        try:
            name = ToolName(call.name)
        except ValueError:
            return ToolResult(None, ToolStatus.DENIED, (monotonic() - started) * 1000)

        result = ToolResult(name, ToolStatus.INVALID_ARGUMENTS, 0)
        try:
            request = _INPUT[name].model_validate(call.arguments)
        except ValidationError:
            return replace(result, elapsed_ms=(monotonic() - started) * 1000)
        limit = min(self.timeout_seconds, timeout_seconds)
        if not isfinite(limit) or limit <= 0:
            return replace(
                result,
                status=ToolStatus.TIMEOUT,
                elapsed_ms=(monotonic() - started) * 1000,
            )
        with open(os.devnull, "w") as diagnostics:
            result = anyio.run(self._invoke, name, request, limit, diagnostics)
        return replace(result, elapsed_ms=(monotonic() - started) * 1000)

    async def _invoke(
        self,
        name: ToolName,
        request: CalculateInput | LookupInput,
        timeout: float,
        diagnostics: TextIO,
    ) -> ToolResult:
        trace = ToolResult(name, ToolStatus.UNAVAILABLE, 0)
        try:
            with anyio.fail_after(timeout):
                transport = stdio_client(self.server, errlog=diagnostics)
                async with Client(transport, input_required_max_rounds=0) as client:
                    trace = replace(trace, protocol_version=client.protocol_version)
                    discovered = await client.list_tools()
                    matches = [tool for tool in discovered.tools if tool.name == name]
                    if (
                        discovered.next_cursor is not None
                        or len(discovered.tools) > 16
                        or len(matches) != 1
                    ):
                        return trace
                    # The SDK also applies the advertised output schema. Use
                    # the local schema as the only accepted contract.
                    if matches[0].output_schema not in (None, _OUTPUT_SCHEMAS[name]):
                        return trace
                    trace = replace(trace, status=ToolStatus.INVALID_OUTPUT)
                    response = await client.call_tool(name, request.model_dump())
            return self._parse(request, trace, response)
        except TimeoutError:
            return replace(trace, status=ToolStatus.TIMEOUT)
        except (
            MCPError,
            OSError,
            ValueError,
            RuntimeError,
            ExceptionGroup,
            anyio.BrokenResourceError,
            anyio.ClosedResourceError,
            anyio.EndOfStream,
        ):
            # SDK exceptions can contain untrusted result content or child diagnostics.
            # A failed handshake/list stays unavailable and a failed response stays invalid.
            return trace

    def _parse(
        self,
        request: CalculateInput | LookupInput,
        trace: ToolResult,
        response: types.CallToolResult,
    ) -> ToolResult:
        size = len(response.model_dump_json(exclude_unset=True).encode())
        trace = replace(trace, output_bytes=size)
        if size > self.max_output_bytes:
            return replace(trace, status=ToolStatus.OUTPUT_LIMIT)
        if response.is_error:
            return replace(trace, status=ToolStatus.TOOL_ERROR)
        try:
            if isinstance(request, CalculateInput):
                output = CalculateOutput.model_validate(response.structured_content)
                answer = str(output.value)
            else:
                output = LookupOutput.model_validate(response.structured_content)
                if output.code != request.code:
                    return trace
                if output.condition is None:
                    return replace(trace, status=ToolStatus.NOT_FOUND)
                answer = f"PostgreSQL SQLSTATE {output.code} is {output.condition}."
        except ValidationError:
            return trace
        data = output.model_dump()
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        assert trace.tool is not None
        return replace(
            trace,
            status=ToolStatus.OK,
            answer=answer,
            data=data,
            source=(
                _ORIGIN[trace.tool]
                if self.bundled_server
                else f"mcp://configured-local-server/{trace.tool}"
            ),
            output_sha256=sha256(canonical).hexdigest(),
        )
