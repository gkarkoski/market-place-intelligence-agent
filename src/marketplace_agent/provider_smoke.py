"""A two-turn provider smoke test with a fixed synthetic tool result."""

from marketplace_agent.application.interfaces.llm import (
    FinishReason,
    LlmMessage,
    LlmProvider,
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
)
from marketplace_agent.config import Settings, load_settings
from marketplace_agent.infrastructure.llm.fake import FakeProvider

_FIXTURE_TOOL = ToolDefinition(
    name="read_fixture",
    description="Return the value of a synthetic fixture.",
    parameters={
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
)
_FIXTURE_CODE = "smoke"
_FIXTURE_VALUE = "violet-4242"


def _run_two_turns(provider: LlmProvider, settings: Settings) -> None:
    first = provider.generate(LlmRequest(
        messages=(LlmMessage("user", "Call read_fixture with code 'smoke'."),),
        system_instruction="After receiving the tool result, output only its value as plain text.",
        tools=(_FIXTURE_TOOL,),
        tool_choice=ToolChoice.REQUIRED,
        timeout_seconds=settings.timeout_seconds,
        max_output_tokens=settings.max_output_tokens,
    ))
    if first.finish_reason is not FinishReason.TOOL_CALLS or len(first.tool_calls) != 1:
        raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
    call = first.tool_calls[0]
    if call.name != _FIXTURE_TOOL.name or call.arguments != {"code": _FIXTURE_CODE}:
        raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)

    final = provider.generate(LlmRequest(
        tool_results=(ToolResult(call.id, call.name, {"value": _FIXTURE_VALUE}),),
        continuation=first.continuation,
        tool_choice=ToolChoice.NONE,
        timeout_seconds=settings.timeout_seconds,
        max_output_tokens=settings.max_output_tokens,
    ))
    if final.finish_reason is not FinishReason.STOP or final.text.strip() != _FIXTURE_VALUE:
        raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)


def _run_live(settings: Settings) -> None:
    if not settings.model or not settings.api_key:
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION)
    from marketplace_agent.infrastructure.llm.gemini import GeminiProvider

    provider = GeminiProvider(settings.model, settings.api_key)
    try:
        provider.verify_model(settings.timeout_seconds)
        _run_two_turns(provider, settings)
    finally:
        provider.close()


def run_provider_smoke(*, live: bool) -> str:
    settings = load_settings()
    if live != (settings.provider == "gemini"):
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION)
    if live:
        _run_live(settings)
    else:
        provider = FakeProvider((
            LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(
                ToolCall("call-1", _FIXTURE_TOOL.name, {"code": _FIXTURE_CODE}),
            )),
            LlmResponse(FinishReason.STOP, text=_FIXTURE_VALUE),
        ))
        try:
            _run_two_turns(provider, settings)
        finally:
            provider.close()
    return settings.provider
