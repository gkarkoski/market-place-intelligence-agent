"""Deterministic scripted LLM adapter for offline demonstrations and tests."""

from collections import deque
from collections.abc import Iterable
from copy import deepcopy

from marketplace_agent.application.interfaces.llm import (
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
)
from marketplace_agent.infrastructure.llm._conversation import Conversation


class FakeProvider:
    def __init__(self, script: Iterable[LlmResponse | ProviderErrorCode]) -> None:
        self._script = deque(deepcopy(step) for step in script)
        self._conversation = Conversation()

    def generate(self, request: LlmRequest) -> LlmResponse:
        self._conversation.prepare(request)
        if not self._script:
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
        step = self._script[0]
        if isinstance(step, ProviderErrorCode):
            self._script.popleft()
            raise ProviderError(step)
        response = self._conversation.accept(step)
        self._script.popleft()
        return response

    def close(self) -> None:
        self._conversation.close()
        self._script.clear()
