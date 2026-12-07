"""Provider-neutral inputs and outputs for a single LLM conversation."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol, TypeAlias

JsonValue: TypeAlias = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"
JsonObject: TypeAlias = dict[str, JsonValue]
MessageRole: TypeAlias = Literal["user", "assistant"]


class FinishReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LIMIT = "limit"
    BLOCKED = "blocked"


class ToolChoice(StrEnum):
    AUTO = "auto"
    REQUIRED = "required"
    NONE = "none"


class ProviderErrorCode(StrEnum):
    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    AUTHENTICATION = "authentication"
    ACCESS_DENIED = "access_denied"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"


class ProviderError(Exception):
    """A normalized failure whose message is safe to display."""

    def __init__(
        self, code: ProviderErrorCode, *, retry_after_seconds: float | None = None
    ) -> None:
        self.code = code
        self.retry_after_seconds = retry_after_seconds
        super().__init__(code.value)

    @property
    def retryable(self) -> bool:
        return self.code in {
            ProviderErrorCode.TIMEOUT,
            ProviderErrorCode.RATE_LIMIT,
            ProviderErrorCode.UNAVAILABLE,
        }


class ContinuationRef:
    """Opaque identity token valid only for the next turn of its conversation."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class LlmMessage:
    role: MessageRole
    text: str


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: JsonObject


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: JsonObject


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    name: str
    payload: JsonObject
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LlmRequest:
    messages: tuple[LlmMessage, ...] = ()
    system_instruction: str | None = None
    tools: tuple[ToolDefinition, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    continuation: ContinuationRef | None = field(default=None, repr=False)
    tool_choice: ToolChoice = ToolChoice.AUTO
    timeout_seconds: float = 20.0
    max_output_tokens: int = 1024


@dataclass(frozen=True, slots=True)
class LlmResponse:
    finish_reason: FinishReason
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    continuation: ContinuationRef | None = field(default=None, repr=False, compare=False)


class LlmProvider(Protocol):
    def generate(self, request: LlmRequest) -> LlmResponse:
        """Generate one turn in this provider instance's conversation."""
        ...

    def close(self) -> None:
        """Release the conversation and reject subsequent turns."""
        ...
