"""Shared protocol validation for conversation-scoped adapters."""

from dataclasses import replace
from math import isfinite

from marketplace_agent.application.interfaces.llm import (
    ContinuationRef,
    FinishReason,
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
    ToolResult,
)


def is_json(value: object, *, depth: int = 0) -> bool:
    if depth > 64:
        return False
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, list):
        return all(is_json(item, depth=depth + 1) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and is_json(item, depth=depth + 1)
            for key, item in value.items()
        )
    return False


class Conversation:
    def __init__(self) -> None:
        self._next_turn: ContinuationRef | None = None
        self._pending: dict[str, str] = {}
        self._seen_ids: set[str] = set()
        self._closed = False

    def prepare(self, request: LlmRequest) -> tuple[ToolResult, ...]:
        if self._closed or request.continuation is not self._next_turn:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        if not request.messages and not request.tool_results:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        if (
            isinstance(request.timeout_seconds, bool)
            or not isinstance(request.timeout_seconds, (int, float))
            or not 0 < request.timeout_seconds <= 2_147_483.647
            or type(request.max_output_tokens) is not int
            or not 1 <= request.max_output_tokens <= 2_147_483_647
        ):
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)

        results: dict[str, ToolResult] = {}
        for result in request.tool_results:
            if (
                result.call_id in results
                or self._pending.get(result.call_id) != result.name
                or type(result.is_error) is not bool
                or not isinstance(result.payload, dict)
                or not is_json(result.payload)
            ):
                raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
            results[result.call_id] = result
        if results.keys() != self._pending.keys() or (results and request.messages):
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        return tuple(results[call_id] for call_id in self._pending)

    def accept(self, response: LlmResponse) -> LlmResponse:
        if bool(response.tool_calls) != (response.finish_reason is FinishReason.TOOL_CALLS):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
        calls: dict[str, str] = {}
        for call in response.tool_calls:
            if (
                not call.id
                or not call.name
                or call.id in calls
                or call.id in self._seen_ids
                or not isinstance(call.arguments, dict)
                or not is_json(call.arguments)
            ):
                raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
            calls[call.id] = call.name

        if response.finish_reason in (FinishReason.LIMIT, FinishReason.BLOCKED):
            self.close()
            return replace(response, continuation=None)
        self._pending = calls
        self._seen_ids.update(calls)
        self._next_turn = ContinuationRef()
        return replace(response, continuation=self._next_turn)

    def close(self) -> None:
        self._closed = True
        self._next_turn = None
        self._pending.clear()
        self._seen_ids.clear()
