"""A two-turn provider smoke test with a fixed synthetic tool result."""

from collections.abc import Callable

from marketplace_agent.application.interfaces.llm import (
    CapabilityCheck,
    FinishReason,
    LlmMessage,
    LlmProvider,
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
    ProviderStage,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
)
from marketplace_agent.application.agent.contracts import MAX_INVESTIGATION_OUTPUT_TOKENS, MAX_INVESTIGATION_SECONDS
from marketplace_agent.config import (
    APPROVED_OLLAMA_MODELS, DEFAULT_OLLAMA_CONTEXT_TOKENS, DEFAULT_OLLAMA_TEMPERATURE, ProviderSelection, Settings,
    load_ollama_url, load_settings, ollama_context_error, valid_ollama_temperature,
)
from marketplace_agent.infrastructure.llm.fake import FakeProvider
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider, OllamaThink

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


def _run_two_turns(
    provider: LlmProvider, timeout: float, output_tokens: int, *, opening: ToolChoice = ToolChoice.REQUIRED,
) -> None:
    first = provider.generate(LlmRequest(
        messages=(LlmMessage("user", "Call read_fixture with code 'smoke'."),),
        system_instruction="After receiving the tool result, output only its value as plain text.",
        tools=(_FIXTURE_TOOL,),
        tool_choice=opening,
        timeout_seconds=timeout,
        max_output_tokens=output_tokens,
    ))
    if first.finish_reason is FinishReason.LIMIT:
        raise ProviderError(ProviderErrorCode.GENERATION_LIMIT, stage=ProviderStage.INITIAL_GENERATION,
                            category="generation_limit")
    if first.finish_reason is not FinishReason.TOOL_CALLS or len(first.tool_calls) != 1:
        raise ProviderError(
            ProviderErrorCode.INVALID_RESPONSE, stage=ProviderStage.INITIAL_GENERATION, category="fixture_validation",
        )
    call = first.tool_calls[0]
    if call.name != _FIXTURE_TOOL.name or call.arguments != {"code": _FIXTURE_CODE}:
        raise ProviderError(
            ProviderErrorCode.INVALID_RESPONSE, stage=ProviderStage.INITIAL_GENERATION, category="fixture_validation",
        )

    final = provider.generate(LlmRequest(
        tool_results=(ToolResult(call.id, call.name, {"value": _FIXTURE_VALUE}),),
        continuation=first.continuation,
        tool_choice=ToolChoice.NONE,
        timeout_seconds=timeout,
        max_output_tokens=output_tokens,
    ))
    if final.finish_reason is FinishReason.LIMIT:
        raise ProviderError(ProviderErrorCode.GENERATION_LIMIT, stage=ProviderStage.CONTINUATION,
                            category="generation_limit")
    if final.finish_reason is not FinishReason.STOP or final.text.strip() != _FIXTURE_VALUE:
        raise ProviderError(
            ProviderErrorCode.INVALID_RESPONSE, stage=ProviderStage.CONTINUATION, category="fixture_validation",
        )


def _run_live(settings: Settings, on_capability: Callable[[CapabilityCheck], None] | None) -> None:
    if not settings.model or not settings.api_key:
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="invalid_configuration")
    from marketplace_agent.infrastructure.llm.gemini import GeminiProvider

    provider = GeminiProvider(settings.model, settings.api_key)
    try:
        capability = provider.verify_model(settings.timeout_seconds)
        if on_capability is not None:
            on_capability(capability)
        _run_two_turns(provider, settings.timeout_seconds, settings.max_output_tokens)
    finally:
        provider.close()


def run_provider_smoke(
    *, live: bool, on_resolved: Callable[[ProviderSelection], None] | None = None,
    on_capability: Callable[[CapabilityCheck], None] | None = None,
) -> str:
    settings = load_settings(on_resolved=on_resolved)
    if live != (settings.provider == "gemini"):
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="invalid_configuration")
    if live:
        _run_live(settings, on_capability)
    else:
        provider = FakeProvider((
            LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(
                ToolCall("call-1", _FIXTURE_TOOL.name, {"code": _FIXTURE_CODE}),
            )),
            LlmResponse(FinishReason.STOP, text=_FIXTURE_VALUE),
        ))
        try:
            _run_two_turns(provider, settings.timeout_seconds, settings.max_output_tokens)
        finally:
            provider.close()
    return settings.provider


def run_ollama_smoke(
    *, live: bool, model: str | None, base_url: str | None = None,
    context_tokens: int = DEFAULT_OLLAMA_CONTEXT_TOKENS, think: OllamaThink = "auto",
    temperature: float = DEFAULT_OLLAMA_TEMPERATURE, timeout_seconds: float = 20.0, max_output_tokens: int = 1024,
    on_resolved: Callable[[ProviderSelection], None], on_capability: Callable[[CapabilityCheck], None],
) -> str:
    approved = model if model in APPROVED_OLLAMA_MODELS else None
    if (not live or approved is None or type(timeout_seconds) not in (int, float)
            or not 0 < timeout_seconds <= MAX_INVESTIGATION_SECONDS or type(max_output_tokens) is not int
            or not 1 <= max_output_tokens <= MAX_INVESTIGATION_OUTPUT_TOKENS
            or ollama_context_error(context_tokens, max_output_tokens) is not None
            or not valid_ollama_temperature(temperature)):
        on_resolved(ProviderSelection("ollama", approved, "cli", "cli" if approved else "unresolved"))
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="invalid_configuration")
    on_resolved(ProviderSelection("ollama", approved, "cli", "cli", context_tokens, think,
                                  timeout_seconds, max_output_tokens, temperature))
    provider = OllamaProvider(approved, base_url=load_ollama_url(base_url), context_tokens=context_tokens, think=think,
                              temperature=temperature)
    try:
        on_capability(provider.verify_model(timeout_seconds))
        _run_two_turns(provider, timeout_seconds, max_output_tokens, opening=ToolChoice.AUTO)
    finally:
        provider.close()
    return "ollama"
