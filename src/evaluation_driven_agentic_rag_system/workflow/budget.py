"""Per-invocation limits for the graph scheduler and provider calls."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from time import monotonic

from ..generation.providers import GenerationResult

CHAT_FRAMING_RESERVE = 64


class BudgetLimit(StrEnum):
    STEPS = "steps"
    RETRIEVAL_CALLS = "retrieval_calls"
    MODEL_CALLS = "model_calls"
    TOOL_CALLS = "tool_calls"
    INPUT_TOKENS = "input_tokens"
    OUTPUT_TOKENS = "output_tokens"
    DURATION = "duration"


class BudgetExceeded(RuntimeError):
    def __init__(self, limit: BudgetLimit) -> None:
        self.limit = limit
        super().__init__(limit.value)


@dataclass(frozen=True, slots=True)
class WorkflowLimits:
    max_steps: int = 16
    max_retrieval_calls: int = 2
    max_model_calls: int = 2
    max_input_tokens: int = 8192
    max_output_tokens: int = 256
    max_duration_seconds: float = 30.0
    max_tool_calls: int = 1

    def __post_init__(self) -> None:
        if (
            self.max_steps < 1
            or min(
                self.max_retrieval_calls,
                self.max_model_calls,
                self.max_input_tokens,
                self.max_output_tokens,
                self.max_tool_calls,
            )
            < 0
        ):
            raise ValueError(
                "Workflow requires a positive step limit and nonnegative call and token limits"
            )
        if not isfinite(self.max_duration_seconds) or self.max_duration_seconds <= 0:
            raise ValueError("Workflow duration must be finite and positive")


@dataclass(frozen=True, slots=True)
class Stage:
    node: str
    duration_ms: float


@dataclass(frozen=True, slots=True)
class BudgetUsage:
    steps: int
    retrieval_calls: int
    model_calls: int
    input_tokens_charged: int
    output_tokens_reserved: int
    reported_input_tokens: int | None
    reported_output_tokens: int | None
    elapsed_ms: float
    tool_calls: int = 0


@dataclass(slots=True)
class RunBudget:
    limits: WorkflowLimits
    started_at: float = field(default_factory=monotonic)
    stages: list[Stage] = field(default_factory=list)
    retrieval_calls: int = 0
    tool_calls: int = 0
    model_calls: int = 0
    input_charged: int = 0
    output_reserved: int = 0
    reported_input: int | None = 0
    reported_output: int | None = 0

    def remaining_seconds(self) -> float:
        return max(
            0.0, self.limits.max_duration_seconds - (monotonic() - self.started_at)
        )

    def check_time(self) -> None:
        if self.remaining_seconds() == 0:
            raise BudgetExceeded(BudgetLimit.DURATION)

    def check_step(self, *, terminal: bool) -> None:
        # The graph can always spend its last step finalizing an abstention.
        if len(self.stages) >= self.limits.max_steps - int(not terminal):
            raise BudgetExceeded(BudgetLimit.STEPS)
        self.check_time()

    def consume_retrieval(self) -> None:
        if self.retrieval_calls >= self.limits.max_retrieval_calls:
            raise BudgetExceeded(BudgetLimit.RETRIEVAL_CALLS)
        self.retrieval_calls += 1

    def consume_tool(self) -> None:
        if self.tool_calls >= self.limits.max_tool_calls:
            raise BudgetExceeded(BudgetLimit.TOOL_CALLS)
        self.tool_calls += 1

    def prompt_bytes_left(self) -> int:
        return max(
            0, self.limits.max_input_tokens - self.input_charged - CHAT_FRAMING_RESERVE
        )

    def reserve_model(self, prompt_bytes: int, wanted_output: int) -> int:
        if self.model_calls >= self.limits.max_model_calls:
            raise BudgetExceeded(BudgetLimit.MODEL_CALLS)
        if prompt_bytes > self.prompt_bytes_left() or self.prompt_bytes_left() == 0:
            raise BudgetExceeded(BudgetLimit.INPUT_TOKENS)
        output = min(
            wanted_output, self.limits.max_output_tokens - self.output_reserved
        )
        if output < 1:
            raise BudgetExceeded(BudgetLimit.OUTPUT_TOKENS)
        self.model_calls += 1
        self.input_charged += prompt_bytes + CHAT_FRAMING_RESERVE
        self.output_reserved += output
        return output

    def record(
        self, result: GenerationResult, prompt_bytes: int, output_cap: int
    ) -> None:
        self.reported_input = _sum_usage(self.reported_input, result.input_tokens)
        self.reported_output = _sum_usage(self.reported_output, result.output_tokens)
        if result.input_tokens is not None:
            self.input_charged += max(
                0, result.input_tokens - prompt_bytes - CHAT_FRAMING_RESERVE
            )
        if self.input_charged > self.limits.max_input_tokens:
            raise BudgetExceeded(BudgetLimit.INPUT_TOKENS)
        if result.output_tokens is not None and result.output_tokens > output_cap:
            raise BudgetExceeded(BudgetLimit.OUTPUT_TOKENS)

    def record_missing_response(self) -> None:
        self.reported_input = self.reported_output = None

    def usage(self) -> BudgetUsage:
        return BudgetUsage(
            len(self.stages),
            self.retrieval_calls,
            self.model_calls,
            self.input_charged,
            self.output_reserved,
            self.reported_input if self.model_calls else None,
            self.reported_output if self.model_calls else None,
            (monotonic() - self.started_at) * 1000,
            self.tool_calls,
        )


def _sum_usage(total: int | None, count: int | None) -> int | None:
    return None if total is None or count is None else total + count
