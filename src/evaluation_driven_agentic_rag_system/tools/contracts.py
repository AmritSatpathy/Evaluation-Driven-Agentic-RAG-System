"""Closed local contracts independent of the MCP server's advertised metadata."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SERVER_NAME = "technical-qa-local-tools"
MAX_MAGNITUDE = 10**12
EXPRESSION = Annotated[
    str, StringConstraints(min_length=1, max_length=128, pattern=r"^[0-9 .()+*/-]+$")
]
SQLSTATE = Annotated[str, StringConstraints(pattern=r"^[0-9A-Z]{5}$")]
CONDITION = Literal[
    "unique_violation",
    "serialization_failure",
    "deadlock_detected",
    "undefined_table",
    "query_canceled",
]


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CalculateInput(ToolModel):
    expression: EXPRESSION


class LookupInput(ToolModel):
    code: SQLSTATE


class CalculateOutput(ToolModel):
    value: Annotated[float, Field(ge=-MAX_MAGNITUDE, le=MAX_MAGNITUDE)]


class LookupOutput(ToolModel):
    code: SQLSTATE
    condition: CONDITION | None
