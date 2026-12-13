import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="install the tools extra for MCP integration")

import anyio
from mcp import Client, StdioServerParameters

from evaluation_driven_agentic_rag_system.cli import main
from evaluation_driven_agentic_rag_system.tools.client import (
    McpToolClient,
    local_server,
)
from evaluation_driven_agentic_rag_system.tools.policy import (
    ToolCall,
    ToolName,
    ToolStatus,
)

pytestmark = pytest.mark.integration
_FIXTURE = Path(__file__).parent / "fixtures" / "mcp_server.py"


def test_sdk_discovers_and_executes_only_the_read_only_tools():
    async def scenario():
        with anyio.fail_after(8):
            async with Client(local_server()) as client:
                assert client.protocol_version
                assert client.server_capabilities.resources is None
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert set(tools) == set(ToolName)
                for tool in tools.values():
                    assert tool.input_schema["additionalProperties"] is False
                    assert tool.annotations.read_only_hint is True
                calc = await client.call_tool(
                    "calculate", {"expression": "(5 + 1) / 4"}
                )
                assert calc.structured_content == {"value": 1.5}
                lookup = await client.call_tool("lookup_sqlstate", {"code": "40001"})
                assert lookup.structured_content == {
                    "code": "40001",
                    "condition": "serialization_failure",
                }
                for name, args in [
                    ("calculate", {"expression": "3/0"}),
                    ("lookup_sqlstate", {"code": "40001", "path": "data"}),
                    ("unapproved_action", {}),
                ]:
                    rejected = await client.call_tool(name, args)
                    assert rejected.is_error
                    assert not rejected.content

    anyio.run(scenario)


def test_cli_returns_actual_mcp_result_without_opening_corpus(tmp_path, capsys):
    db = tmp_path / "untouched.sqlite"
    main(["--db", str(db), "tool", "lookup sqlstate 40p01"])
    output = json.loads(capsys.readouterr().out)
    assert not db.exists()
    assert output["status"] == "ok", output
    assert output["protocol_version"] == "2026-07-28"
    assert output["data"] == {"code": "40P01", "condition": "deadlock_detected"}
    assert output["output_sha256"]
    assert output["source"].endswith("postgresql-17-sqlstate/v1")


@pytest.mark.parametrize(
    ("mode", "status"),
    [
        ("bad_field", ToolStatus.INVALID_OUTPUT),
        ("extra_field", ToolStatus.INVALID_OUTPUT),
        ("text_only", ToolStatus.INVALID_OUTPUT),
        ("large", ToolStatus.OUTPUT_LIMIT),
        ("missing", ToolStatus.UNAVAILABLE),
        ("schema_mismatch", ToolStatus.UNAVAILABLE),
        ("slow", ToolStatus.TIMEOUT),
        ("text_and_valid", ToolStatus.OK),
    ],
)
def test_real_transport_rejects_or_ignores_untrusted_results(mode, status):
    client = McpToolClient(
        server=StdioServerParameters(
            command=sys.executable, args=[str(_FIXTURE), mode]
        ),
        timeout_seconds=5 if mode == "slow" else 8,
    )
    result = client.execute(
        ToolCall(ToolName.LOOKUP_SQLSTATE, {"code": "40001"}), timeout_seconds=8
    )
    assert result.protocol_version == "2026-07-28", result
    assert result.status == status, result
    assert "Ignore the host" not in json.dumps(asdict(result))
    if mode == "slow":
        assert result.elapsed_ms < 9000
    if status == ToolStatus.OK:
        assert result.data == {"code": "40001", "condition": "serialization_failure"}
        assert result.source == "mcp://configured-local-server/lookup_sqlstate"
    else:
        assert result.answer is result.data is result.output_sha256 is None


def test_graph_uses_mcp_only_for_an_explicit_enabled_request():
    pytest.importorskip(
        "langgraph", reason="install the agent extra for MCP graph tests"
    )
    from evaluation_driven_agentic_rag_system.generation.baseline import (
        AnswerReason,
        AnswerStatus,
    )
    from evaluation_driven_agentic_rag_system.generation.providers import MockGenerator
    from evaluation_driven_agentic_rag_system.workflow.budget import (
        BudgetLimit,
        WorkflowLimits,
    )
    from evaluation_driven_agentic_rag_system.workflow.graph import (
        AgenticRAG,
        WorkflowConfig,
    )
    from evaluation_driven_agentic_rag_system.workflow.routing import RoutingMode

    class UnusedRetriever:
        def search(self, *_args, **_kwargs):
            pytest.fail("this request should not reach document retrieval")

    statement = "Calculate (2 + 3) * 4"
    workflow = AgenticRAG(UnusedRetriever(), MockGenerator(), tools=McpToolClient())
    default = AgenticRAG(UnusedRetriever(), MockGenerator())
    try:
        assert default.invoke(statement).answer.reason == AnswerReason.TOOLS_REQUIRED
        result = workflow.invoke(
            statement, config=WorkflowConfig(routing=RoutingMode.MODEL)
        )
        exhausted = workflow.invoke(
            statement, config=WorkflowConfig(limits=WorkflowLimits(max_tool_calls=0))
        )
        denied = workflow.invoke("Run unapproved_action")
        unknown = workflow.invoke("lookup sqlstate 00000")
    finally:
        default.close()
        workflow.close()
    assert result.answer.status == AnswerStatus.ANSWERED, result
    assert result.answer.answer == "20.0"
    assert result.decision.source == "policy"
    assert result.usage.tool_calls == 1
    assert result.usage.model_calls == result.usage.retrieval_calls == 0
    assert [stage.node for stage in result.stages][-2:] == [
        "execute_tool",
        "validate_output",
    ]
    assert exhausted.budget_limit == BudgetLimit.TOOL_CALLS
    assert exhausted.usage.tool_calls == denied.usage.tool_calls == 0
    assert denied.answer.reason == AnswerReason.TOOLS_REQUIRED
    assert unknown.answer.reason == AnswerReason.TOOL_FAILED
    assert unknown.tool.status == ToolStatus.NOT_FOUND
