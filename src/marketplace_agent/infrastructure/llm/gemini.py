"""Gemini Developer API adapter for one in-memory conversation."""

from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import ceil, isfinite
from typing import TypeVar

import google.genai as genai
import httpx2
from google.genai import errors, types

from marketplace_agent.application.interfaces.llm import (
    FinishReason,
    LlmRequest,
    LlmResponse,
    ProviderError,
    ProviderErrorCode,
    TokenUsage,
    ToolCall,
    ToolChoice,
    ToolResult,
)
from marketplace_agent.infrastructure.llm._conversation import Conversation, is_json

T = TypeVar("T")

_TOOL_MODES = {ToolChoice.AUTO: "AUTO", ToolChoice.REQUIRED: "ANY", ToolChoice.NONE: "NONE"}
_BLOCKED_REASONS = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR",
}


def _http_options(timeout_seconds: float) -> types.HttpOptions:
    return types.HttpOptions(
        timeout=ceil(timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(attempts=1),
    )


def _api_error(error: errors.APIError) -> ProviderError:
    body = error.details if isinstance(error.details, dict) else {}
    envelope = body.get("error", body)
    details = envelope.get("details", []) if isinstance(envelope, dict) else []
    entries = [entry for entry in details if isinstance(entry, dict)] if isinstance(details, list) else []
    if error.code == 401 or error.status == "UNAUTHENTICATED" or any(
        entry.get("reason") == "API_KEY_INVALID" for entry in entries
    ):
        code = ProviderErrorCode.AUTHENTICATION
    elif error.code in (402, 403):
        code = ProviderErrorCode.ACCESS_DENIED
    elif error.code in (404, 501):
        code = ProviderErrorCode.UNSUPPORTED_CAPABILITY
    elif error.code == 429:
        code = ProviderErrorCode.RATE_LIMIT
    elif error.code in (408, 504):
        code = ProviderErrorCode.TIMEOUT
    elif error.code >= 500:
        code = ProviderErrorCode.UNAVAILABLE
    else:
        code = ProviderErrorCode.INVALID_REQUEST

    header = error.response.headers.get("retry-after") if error.response is not None else None
    retry_after = _retry_after(header)
    if retry_after is None:
        for entry in entries:
            if entry.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                delay = entry.get("retryDelay")
                if isinstance(delay, str) and delay.endswith("s"):
                    retry_after = _retry_after(delay[:-1])
                    if retry_after is not None:
                        break
    return ProviderError(code, retry_after_seconds=retry_after)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            return None
        delay = (retry_at - datetime.now(UTC)).total_seconds()
    return max(0.0, delay) if isfinite(delay) else None


def _call_sdk(operation: Callable[[], T]) -> T:
    try:
        return operation()
    except errors.APIError as exception:
        failure = _api_error(exception)
    except httpx2.TimeoutException:
        failure = ProviderError(ProviderErrorCode.TIMEOUT)
    except httpx2.TransportError:
        failure = ProviderError(ProviderErrorCode.UNAVAILABLE)
    except ValueError:
        failure = ProviderError(ProviderErrorCode.INVALID_RESPONSE)
    # Raise outside the SDK exception handler so the raw error is not chained.
    raise failure


def _token_usage(usage: types.GenerateContentResponseUsageMetadata | None) -> TokenUsage:
    if usage is None:
        return TokenUsage()
    counts = (
        usage.prompt_token_count, usage.candidates_token_count, usage.total_token_count,
        usage.cached_content_token_count, usage.thoughts_token_count,
    )
    if any(count is not None and count < 0 for count in counts):
        raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
    return TokenUsage(*counts)


def _tool_result(result: ToolResult, native_call: types.FunctionCall) -> types.Part:
    field = "error" if result.is_error else "result"
    return types.Part(function_response=types.FunctionResponse(
        id=native_call.id, name=native_call.name, response={field: deepcopy(result.payload)}
    ))


class GeminiProvider:
    def __init__(
        self, model: str, api_key: str, *, transport: httpx2.BaseTransport | None = None
    ) -> None:
        self._model = model
        self._client: genai.Client | None = _call_sdk(lambda: genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com/",
                api_version="v1beta",
                client_args={"transport": transport, "follow_redirects": False},
            ),
        ))
        self._conversation = Conversation()
        self._history: list[types.Content] = []
        self._declarations: list[types.FunctionDeclaration] = []
        self._system_instruction: str | None = None
        self._pending_calls: list[types.FunctionCall] = []
        self._native_ids: set[str] = set()
        self._call_count = 0

    def verify_model(self, timeout_seconds: float) -> None:
        if self._client is None:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        models = self._client.models
        model = _call_sdk(lambda: models.get(
            model=self._model,
            config=types.GetModelConfig(http_options=_http_options(timeout_seconds)),
        ))
        if "generateContent" not in (model.supported_actions or ()):
            raise ProviderError(ProviderErrorCode.UNSUPPORTED_CAPABILITY)

    def generate(self, request: LlmRequest) -> LlmResponse:
        results = self._conversation.prepare(request)
        if self._client is None:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        contents = list(self._history)
        if results:
            contents.append(types.Content(role="tool", parts=[
                _tool_result(result, call)
                for result, call in zip(results, self._pending_calls, strict=True)
            ]))
        contents.extend(types.Content(
            role="model" if message.role == "assistant" else "user",
            parts=[types.Part(text=message.text)],
        ) for message in request.messages)
        declarations = self._tool_declarations(request)
        instruction = request.system_instruction or self._system_instruction
        config = types.GenerateContentConfig(
            http_options=_http_options(request.timeout_seconds),
            system_instruction=instruction,
            max_output_tokens=request.max_output_tokens,
            candidate_count=1,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode=_TOOL_MODES[request.tool_choice],
            )) if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        models = self._client.models
        raw = _call_sdk(lambda: models.generate_content(
            model=self._model, contents=contents, config=config,
        ))
        response, content, calls = self._normalize_response(raw)
        response = self._conversation.accept(response)
        if response.continuation is None:
            self.close()
            return response

        assert content is not None
        self._history = [*contents, content]
        self._declarations = declarations
        self._system_instruction = instruction
        self._pending_calls = calls
        self._native_ids.update(call.id for call in calls if call.id is not None)
        self._call_count += len(calls)
        return response

    def _tool_declarations(self, request: LlmRequest) -> list[types.FunctionDeclaration]:
        if not request.tools:
            if request.tool_choice is ToolChoice.REQUIRED and not self._declarations:
                raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
            return self._declarations
        declarations: dict[str, types.FunctionDeclaration] = {}
        for tool in request.tools:
            if (
                not tool.name or tool.name in declarations or not isinstance(tool.parameters, dict)
                or tool.parameters.get("type") != "object" or not is_json(tool.parameters)
            ):
                raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
            declarations[tool.name] = types.FunctionDeclaration(
                name=tool.name, description=tool.description,
                parameters_json_schema=deepcopy(tool.parameters),
            )
        return list(declarations.values())

    def _normalize_response(self, raw: types.GenerateContentResponse) -> tuple[
        LlmResponse, types.Content | None, list[types.FunctionCall]
    ]:
        usage = _token_usage(raw.usage_metadata)
        block_reason = raw.prompt_feedback.block_reason if raw.prompt_feedback else None
        if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
            return LlmResponse(FinishReason.BLOCKED, usage=usage), None, []
        if not raw.candidates or len(raw.candidates) != 1:
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
        candidate = raw.candidates[0]
        if candidate.finish_reason in _BLOCKED_REASONS:
            return LlmResponse(FinishReason.BLOCKED, usage=usage), None, []
        if candidate.finish_reason == "MAX_TOKENS":
            return LlmResponse(FinishReason.LIMIT, usage=usage), None, []
        if candidate.finish_reason != "STOP" or not candidate.content or not candidate.content.parts:
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)

        content = candidate.content
        native_ids = set(self._native_ids)
        native_calls: list[types.FunctionCall] = []
        calls: list[ToolCall] = []
        text: list[str] = []
        for part in content.parts:
            call = part.function_call
            if call is not None:
                if not call.name or (call.id is not None and (not call.id or call.id in native_ids)):
                    raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
                arguments = {} if call.args is None else call.args
                if not isinstance(arguments, dict) or not is_json(arguments):
                    raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
                if call.id is not None:
                    native_ids.add(call.id)
                native_calls.append(call)
                call_id = f"call-{self._call_count + len(calls) + 1}"
                calls.append(ToolCall(call_id, call.name, deepcopy(arguments)))
            elif part.text is not None and not part.thought:
                text.append(part.text)
        visible_text = "".join(text)
        if not calls and not visible_text.strip():
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE)
        reason = FinishReason.TOOL_CALLS if calls else FinishReason.STOP
        return LlmResponse(reason, visible_text, tuple(calls), usage), content, native_calls

    def close(self) -> None:
        self._conversation.close()
        self._history.clear()
        self._declarations.clear()
        self._system_instruction = None
        self._pending_calls.clear()
        self._native_ids.clear()
        self._call_count = 0
        client, self._client = self._client, None
        if client is not None:
            _call_sdk(client.close)
