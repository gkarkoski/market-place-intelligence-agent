"""Provider-neutral inputs and outputs for a single LLM conversation."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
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
    CONTEXT_LIMIT = "context_limit"
    GENERATION_LIMIT = "generation_limit"
    RATE_LIMIT = "rate_limit"
    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"


class ProviderStage(StrEnum):
    CONFIGURATION = "configuration"
    METADATA_LOOKUP = "metadata_lookup"
    CAPABILITY_VALIDATION = "capability_validation"
    INITIAL_GENERATION = "initial_generation"
    CONTINUATION = "continuation"
    CLOSE = "close"


@dataclass(frozen=True, slots=True)
class CapabilityCheck:
    required: str
    outcome: Literal["supported", "unsupported", "unknown"]


@dataclass(frozen=True, slots=True)
class HttpDiagnostic:
    route: str | None
    transport_stage: str
    elapsed_ms: float
    exception_type: str | None = None
    errno: int | None = None
    winerror: int | None = None


@dataclass(frozen=True, slots=True)
class ProviderDiagnostic:
    error_code: ProviderErrorCode
    stage: ProviderStage
    category: str
    retryable: bool
    retry_after_seconds: float | None
    http_status: int | None
    provider_status: str | None
    request_id: str | None
    capability: CapabilityCheck | None
    http: HttpDiagnostic | None = None


class ProviderError(Exception):
    """A normalized failure whose message is safe to display."""

    def __init__(
        self, code: ProviderErrorCode, *, retry_after_seconds: float | None = None,
        stage: ProviderStage | None = None, category: str | None = None,
        http_status: int | None = None, provider_status: str | None = None,
        request_id: str | None = None, capability: CapabilityCheck | None = None,
        http: HttpDiagnostic | None = None,
    ) -> None:
        self.code = code
        self.retry_after_seconds = retry_after_seconds
        self.stage = stage
        self._category = category
        self._http_status = http_status
        self._provider_status = provider_status
        self._request_id = request_id
        self.capability = capability
        self._http = http
        super().__init__(code.value)

    @property
    def retryable(self) -> bool:
        return self.code in {
            ProviderErrorCode.TIMEOUT,
            ProviderErrorCode.RATE_LIMIT,
            ProviderErrorCode.UNAVAILABLE,
        }

    def diagnostic(self, stage: ProviderStage, *, capability: CapabilityCheck | None = None) -> ProviderDiagnostic:
        retry_after = self.retry_after_seconds
        if retry_after is not None and (not isfinite(retry_after) or retry_after < 0):
            retry_after = None
        return ProviderDiagnostic(
            self.code, self.stage or stage, self._category or "provider_error", self.retryable, retry_after,
            self._http_status, self._provider_status, self._request_id, self.capability or capability, self._http,
        )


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
