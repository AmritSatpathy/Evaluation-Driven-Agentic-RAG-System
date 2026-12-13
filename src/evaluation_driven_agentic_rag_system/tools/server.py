"""Official MCP stdio server for a fixed, read-only technical tool set."""

import sqlite3
from contextlib import closing

import anyio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from .calculator import calculate
from .contracts import (
    SERVER_NAME,
    CalculateInput,
    CalculateOutput,
    LookupInput,
    LookupOutput,
)
from .policy import ToolName

# Curated subset of Appendix A of the PostgreSQL 17 documentation.
_SQLSTATES = (
    ("23505", "unique_violation"),
    ("40001", "serialization_failure"),
    ("40P01", "deadlock_detected"),
    ("42P01", "undefined_table"),
    ("57014", "query_canceled"),
)
_READ_ONLY = types.ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_TOOLS = (
    types.Tool(
        name=ToolName.CALCULATE,
        description="Evaluate bounded arithmetic with numbers and parentheses.",
        input_schema=CalculateInput.model_json_schema(),
        output_schema=CalculateOutput.model_json_schema(),
        annotations=_READ_ONLY,
    ),
    types.Tool(
        name=ToolName.LOOKUP_SQLSTATE,
        description="Look up a PostgreSQL 17 SQLSTATE in the curated subset.",
        input_schema=LookupInput.model_json_schema(),
        output_schema=LookupOutput.model_json_schema(),
        annotations=_READ_ONLY,
    ),
)


def _lookup(code: str) -> LookupOutput:
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute(
            "CREATE TABLE sqlstates (code TEXT PRIMARY KEY, condition TEXT NOT NULL)"
        )
        database.executemany("INSERT INTO sqlstates VALUES (?, ?)", _SQLSTATES)
        database.execute("PRAGMA query_only = ON")
        row = database.execute(
            "SELECT condition FROM sqlstates WHERE code = ?", (code,)
        ).fetchone()
    return LookupOutput(code=code, condition=row[0] if row else None)


async def _list_tools(
    _context: object, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(tools=list(_TOOLS))


async def _call_tool(
    _context: object, params: types.CallToolRequestParams
) -> types.CallToolResult:
    try:
        if params.name == ToolName.CALCULATE:
            calculation = CalculateInput.model_validate(params.arguments)
            output = CalculateOutput(value=calculate(calculation.expression))
        elif params.name == ToolName.LOOKUP_SQLSTATE:
            request = LookupInput.model_validate(params.arguments)
            output = _lookup(request.code)
        else:
            return types.CallToolResult(is_error=True, content=[])
    except (ValueError, sqlite3.Error):
        return types.CallToolResult(is_error=True, content=[])
    return types.CallToolResult(content=[], structured_content=output.model_dump())


async def _serve() -> None:
    server = Server(
        SERVER_NAME, version="1", on_list_tools=_list_tools, on_call_tool=_call_tool
    )
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(_serve)
