import pytest

from marketplace_agent.application.interfaces.llm import (
    FinishReason,
    LlmMessage,
    LlmProvider,
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from marketplace_agent.infrastructure.llm.fake import FakeProvider

_START = LlmRequest(messages=(LlmMessage("user", "Call the fixture tool."),))
_CALLS = LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(
    ToolCall("call-1", "read_fixture", {"code": "first"}),
    ToolCall("call-2", "read_fixture", {"code": "second"}),
))
_FINAL = LlmResponse(FinishReason.STOP, "fixture result")


def test_fake_has_deterministic_outputs_with_isolated_contexts() -> None:
    first: LlmProvider = FakeProvider((_CALLS, _FINAL))
    second: LlmProvider = FakeProvider((_CALLS, _FINAL))
    turn_a, turn_b = first.generate(_START), second.generate(_START)
    assert turn_a == turn_b
    assert turn_a.usage == TokenUsage()
    assert turn_a.continuation is not turn_b.continuation
    turn_a.tool_calls[0].arguments["code"] = "changed by the caller"
    assert turn_b.tool_calls[0].arguments == {"code": "first"}

    tool_results = (
        ToolResult("call-2", "read_fixture", {"value": "b"}),
        ToolResult("call-1", "read_fixture", {"value": "a"}),
    )
    with pytest.raises(ProviderError, match="invalid_request"):
        second.generate(LlmRequest(tool_results=tool_results, continuation=turn_a.continuation))
    assert first.generate(LlmRequest(tool_results=tool_results, continuation=turn_a.continuation)) == _FINAL
    first.close()
    first.close()
    with pytest.raises(ProviderError, match="invalid_request"):
        first.generate(_START)
    assert second.generate(LlmRequest(tool_results=tool_results, continuation=turn_b.continuation)) == _FINAL


def test_fake_can_replay_an_error_then_exhausts_script() -> None:
    provider = FakeProvider((ProviderErrorCode.TIMEOUT,))
    with pytest.raises(ProviderError, match="timeout") as failure:
        provider.generate(_START)
    assert failure.value.retryable
    with pytest.raises(ProviderError, match="invalid_response") as failure:
        provider.generate(_START)
    assert not failure.value.retryable


def test_fake_rejects_duplicate_call_ids() -> None:
    provider = FakeProvider((LlmResponse(
        FinishReason.TOOL_CALLS, tool_calls=(_CALLS.tool_calls[0], _CALLS.tool_calls[0]),
    ),))
    with pytest.raises(ProviderError, match="invalid_response"):
        provider.generate(_START)
