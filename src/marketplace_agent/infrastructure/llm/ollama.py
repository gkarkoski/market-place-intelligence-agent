"""Native Ollama chat adapter with one private conversation per instance."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from http.client import HTTPException
from json import dumps, loads
from math import isfinite
from re import fullmatch
from time import perf_counter
from typing import Literal, NoReturn, cast

from marketplace_agent.application.interfaces.llm import (
    CapabilityCheck, FinishReason, HttpDiagnostic, JsonObject, JsonValue, LlmRequest, LlmResponse,
    ProviderError, ProviderErrorCode, ProviderStage, TokenUsage, ToolCall, ToolChoice, ToolDefinition, ToolResult,
)
from marketplace_agent.config import DEFAULT_OLLAMA_CONTEXT_TOKENS, DEFAULT_OLLAMA_TEMPERATURE, ollama_context_error, valid_ollama_temperature
from marketplace_agent.infrastructure.llm._conversation import Conversation, is_json
from marketplace_agent.infrastructure.llm._ollama_http import (
    MAX_BODY_BYTES, HttpReply, LocalHttp, http_diagnostic, http_failure, loopback_address, remaining,
)

OllamaThink = Literal["auto", "on", "off"]
_CHECKED_SERVER_VERSION = "0.40.21"
_ATOM = r"[A-Za-z0-9_.:-]{1,128}"
# Ollama 0.40.21 promptTooLongMessage and the pinned llama.cpp b12973 runner's
# exceed_context_size_error messages, flattened by the Ollama chat API.
_CHAT_CONTEXT_ERRORS = (
    "the prompt is longer than the context length currently available to the model; "
    "shorten the prompt, adjust the context length in settings, or use a model with a longer context length",
    r"request \([0-9]+ tokens\) exceeds the available context size \([0-9]+ tokens\), try increasing it",
    r"input \([0-9]+ tokens\) is larger than the max context size \([0-9]+ tokens\)\. skipping",
)
_CONTEXT_ERRORS = (
    r"(?:the )?input length exceeds (?:the |maximum )?context length",
    r"input exceeds maximum context length and cannot be truncated further",
    r"input after truncation exceeds maximum context length",
    r"input length \([0-9]+\) exceeds (?:the )?(?:maximum )?context length \([0-9]+\)",
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON property.")
    return obj


def _object(body: bytes) -> JsonObject:
    obj = loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(obj, dict) or not is_json(obj):
        raise ValueError("Expected a JSON object.")
    # Reject lone surrogates before accepting anything into the replay history.
    dumps(obj, ensure_ascii=False).encode("utf-8")
    return obj


def _http_error(
    reply: HttpReply, stage: ProviderStage, model: str, diagnostic: HttpDiagnostic, error_message: str = "",
) -> ProviderError:
    status = reply.status
    model_missing = error_message in {
        f"model '{model}' not found", f'model "{model}" not found',
        f"model '{model}' not found, try pulling it first",
    }
    retry_after = None
    if reply.retry_after and fullmatch(r"[0-9]{1,10}", reply.retry_after):
        retry_after = float(reply.retry_after)
    code, category = {
        401: (ProviderErrorCode.AUTHENTICATION, "http_error"),
        403: (ProviderErrorCode.ACCESS_DENIED, "http_error"),
        408: (ProviderErrorCode.TIMEOUT, "request_timeout"),
        429: (ProviderErrorCode.RATE_LIMIT, "http_error"),
        501: (ProviderErrorCode.UNSUPPORTED_CAPABILITY, "http_error"),
        502: (ProviderErrorCode.UNAVAILABLE, "server_unavailable"),
        503: (ProviderErrorCode.UNAVAILABLE, "server_unavailable"),
        504: (ProviderErrorCode.TIMEOUT, "request_timeout"),
    }.get(status, (ProviderErrorCode.UNAVAILABLE if status >= 500 else ProviderErrorCode.INVALID_REQUEST, "http_error"))
    if status == 404 and model_missing:
        code, category = ProviderErrorCode.INVALID_CONFIGURATION, "model_not_found"
    chat_context_error = status == 400 and diagnostic.route == "/api/chat" and any(
        fullmatch(pattern, error_message) for pattern in _CHAT_CONTEXT_ERRORS
    )
    known_context_error = status in {400, 413, 500} and any(
        fullmatch(pattern, error_message) for pattern in _CONTEXT_ERRORS
    )
    if chat_context_error or known_context_error:
        code, category = ProviderErrorCode.CONTEXT_LIMIT, "context_limit"
    return ProviderError(code, stage=stage, category=category, http_status=status, retry_after_seconds=retry_after,
                         http=diagnostic)


def _tool_definitions(tools: tuple[ToolDefinition, ...]) -> list[JsonObject]:
    if len({tool.name for tool in tools}) != len(tools):
        raise ProviderError(ProviderErrorCode.INVALID_REQUEST, category="duplicate_tool_definition")
    for tool in tools:
        if (not fullmatch(_ATOM, tool.name) or not isinstance(tool.parameters, dict)
                or tool.parameters.get("type") != "object" or not is_json(tool.parameters)):
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST, category="invalid_tool_definition")
    return [
        {"type": "function", "function": {
            "name": tool.name, "description": tool.description, "parameters": deepcopy(tool.parameters),
        }} for tool in tools
    ]


def _usage(raw: JsonObject) -> TokenUsage:
    counts: list[int | None] = []
    for key in ("prompt_eval_count", "eval_count", "prompt_eval_cached_count"):
        value = raw.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_token_usage")
        counts.append(value)
    return TokenUsage(input_tokens=counts[0], output_tokens=counts[1], cached_input_tokens=counts[2])


@dataclass(frozen=True, slots=True)
class _PendingCall:
    id: str
    name: str
    native_id: str | None

    def tool_message(self, result: ToolResult) -> JsonObject:
        data = {"call_id": self.id, "is_error": result.is_error, "payload": result.payload}
        message: JsonObject = {"role": "tool", "tool_name": self.name, "content": dumps(data, ensure_ascii=False)}
        if self.native_id is not None:
            message["tool_call_id"] = self.native_id
        return message


class OllamaProvider:
    def __init__(
        self, model: str, *, base_url: str = "http://localhost:11434", context_tokens: int = DEFAULT_OLLAMA_CONTEXT_TOKENS,
        think: OllamaThink = "auto", temperature: float | None = DEFAULT_OLLAMA_TEMPERATURE,
        final_schema: JsonObject | None = None,
        transport: Callable[[str, str, JsonObject | None, float], HttpReply] | None = None,
        clock: Callable[[], float] = perf_counter,
        on_limited_response: Callable[[ProviderStage, JsonObject], None] | None = None,
    ) -> None:
        try:
            address = loopback_address(base_url)
        except ValueError:
            raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, stage=ProviderStage.CONFIGURATION,
                                category="invalid_ollama_endpoint") from None
        if (not isinstance(model, str) or not fullmatch(_ATOM, model)
                or ollama_context_error(context_tokens, 0) is not None
                or (temperature is not None and not valid_ollama_temperature(temperature))
                or think not in {"auto", "on", "off"} or (final_schema is not None and not is_json(final_schema))):
            raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, stage=ProviderStage.CONFIGURATION,
                                category="invalid_ollama_options")
        self._model = model
        self._context_tokens = context_tokens
        self._temperature = temperature
        self._think = None if think == "auto" else think == "on"
        self._final_schema = deepcopy(final_schema)
        self._exchange = transport if transport is not None else LocalHttp(address, clock)
        self._clock = clock
        self._on_limited_response = on_limited_response
        self._conversation = Conversation()
        self._metadata: JsonObject | None = None
        self._history: list[JsonObject] = []
        self._tools: list[JsonObject] = []
        self._pending: list[_PendingCall] = []
        self._native_ids: set[str] = set()
        self._call_count = 0
        self._closed = False

    def _request(
        self, method: str, path: str, payload: JsonObject | None, deadline: float, stage: ProviderStage,
    ) -> JsonObject:
        started = self._clock()
        status = None
        try:
            remaining(deadline, self._clock)
            reply = self._exchange(method, path, payload, deadline)
            status = reply.status
            remaining(deadline, self._clock)
        except ProviderError as error:
            if error.stage is None:
                error.stage = stage
            raise
        except (OSError, ValueError, HTTPException) as error:
            failure = http_failure(error, http_diagnostic(path, "exchange", self._clock() - started, error), status)
            failure.stage = stage
            raise failure from None
        decode_error = None
        try:
            raw = _object(reply.body) if len(reply.body) <= MAX_BODY_BYTES else None
        except (ValueError, RecursionError) as error:
            raw = None
            decode_error = error
        if reply.status != 200:
            message = raw.get("error") if raw else None
            diagnostic = http_diagnostic(path, "response_status", self._clock() - started, decode_error)
            raise _http_error(reply, stage, self._model, diagnostic, message if isinstance(message, str) else "")
        if raw is None or "error" in raw:
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, stage=stage, category="invalid_json_response",
                                http_status=reply.status,
                                http=http_diagnostic(path, "decode_response", self._clock() - started, decode_error))
        return raw

    def _inspect_model(self, deadline: float) -> JsonObject:
        stage = ProviderStage.METADATA_LOOKUP
        version = self._request("GET", "/api/version", None, deadline, stage)
        if version.get("version") != _CHECKED_SERVER_VERSION:
            self._unsupported("preserve_context", "unknown")
        status = self._request("GET", "/api/status", None, deadline, stage).get("cloud")
        if not isinstance(status, dict) or status.get("disabled") is not True:
            outcome = "unsupported" if isinstance(status, dict) and status.get("disabled") is False else "unknown"
            self._unsupported("local_only", outcome)
        metadata = self._request("POST", "/api/show", {
            "model": self._model, "options": {"num_ctx": self._context_tokens},
        }, deadline, stage)
        if metadata.get("remote_host") or metadata.get("remote_model"):
            self._unsupported("local_model", "unsupported")
        reported_context = metadata.get("serving_context_length")
        if type(reported_context) is int and 0 < reported_context < self._context_tokens:
            raise ProviderError(ProviderErrorCode.CONTEXT_LIMIT, stage=stage, category="context_limit")
        self._metadata = metadata
        return metadata

    @staticmethod
    def _unsupported(required: str, outcome: Literal["unsupported", "unknown"]) -> NoReturn:
        raise ProviderError(ProviderErrorCode.UNSUPPORTED_CAPABILITY, stage=ProviderStage.CAPABILITY_VALIDATION,
                            category="capability_check", capability=CapabilityCheck(required, outcome))

    def _check_model(self, deadline: float, *, tools: bool) -> None:
        metadata = self._metadata if self._metadata is not None else self._inspect_model(deadline)
        actions = metadata.get("capabilities")
        if isinstance(actions, list) and any(not isinstance(action, str) for action in actions):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, stage=ProviderStage.METADATA_LOOKUP,
                                category="invalid_model_metadata")
        for required in (("completion", "tools") if tools else ("completion",)):
            if not isinstance(actions, list):
                self._unsupported(required, "unknown")
            if required not in actions:
                self._unsupported(required, "unsupported")
        if self._think is not None:
            info = metadata.get("thinking")
            values = info.get("values") if isinstance(info, dict) else None
            if not isinstance(values, list):
                self._unsupported("thinking_value", "unknown")
            if not any(value is self._think for value in values):
                self._unsupported("thinking_value", "unsupported")

    def verify_model(self, timeout_seconds: float) -> CapabilityCheck:
        if self._closed or type(timeout_seconds) not in (int, float) or not isfinite(timeout_seconds) or (
            not 0 < timeout_seconds <= 2_147_483.647
        ):
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST, stage=ProviderStage.METADATA_LOOKUP)
        self._check_model(self._clock() + timeout_seconds, tools=True)
        return CapabilityCheck("tools", "supported")

    def generate(self, request: LlmRequest) -> LlmResponse:
        stage = ProviderStage.CONTINUATION if request.continuation is not None else ProviderStage.INITIAL_GENERATION
        started = self._clock()
        try:
            results = self._conversation.prepare(request)
            if request.tool_choice is ToolChoice.REQUIRED:
                self._unsupported("tool_choice_required", "unsupported")
            if request.max_output_tokens >= self._context_tokens:
                raise ProviderError(ProviderErrorCode.CONTEXT_LIMIT, category="context_limit")
            return self._generate(request, results, started + request.timeout_seconds, stage)
        except ProviderError as error:
            if error.stage is None:
                error.stage = stage
            raise

    def _generate(
        self, request: LlmRequest, results: tuple[ToolResult, ...], deadline: float, stage: ProviderStage,
    ) -> LlmResponse:
        if request.continuation is not None and request.system_instruction is not None:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST, category="system_instruction_changed")
        tools = _tool_definitions(request.tools) if request.tools else self._tools
        enabled_tools = tools if request.tool_choice is ToolChoice.AUTO else []
        self._check_model(deadline, tools=bool(enabled_tools))
        messages = list(self._history)
        if request.system_instruction is not None:
            messages.append({"role": "system", "content": request.system_instruction})
        messages.extend(pending.tool_message(result) for pending, result in zip(self._pending, results, strict=True))
        messages.extend({"role": message.role, "content": message.text} for message in request.messages)
        options: JsonObject = {"num_ctx": self._context_tokens, "num_predict": request.max_output_tokens}
        if self._temperature is not None:
            options["temperature"] = self._temperature
        body: JsonObject = {
            "model": self._model, "messages": messages, "stream": False, "truncate": False, "shift": False,
            "options": options,
        }
        if self._think is not None:
            body["think"] = self._think
        if enabled_tools:
            body["tools"] = enabled_tools
        if request.tool_choice is ToolChoice.NONE and self._final_schema is not None:
            body["format"] = self._final_schema

        raw = self._request("POST", "/api/chat", body, deadline, stage)
        if self._on_limited_response is not None and raw.get("done_reason") == "length":
            self._on_limited_response(stage, raw)
        response, native_message, pending = self._normalize(raw, tools_enabled=bool(enabled_tools))
        response = self._conversation.accept(response)
        if response.continuation is None:
            self.close()
        else:
            assert native_message is not None
            self._history = [*messages, native_message]
            self._tools = tools
            self._pending = pending
            self._call_count += len(pending)
            self._native_ids.update(call.native_id for call in pending if call.native_id is not None)
        return response

    def _normalize(
        self, raw: JsonObject, *, tools_enabled: bool,
    ) -> tuple[LlmResponse, JsonObject | None, list[_PendingCall]]:
        reason = raw.get("done_reason")
        if raw.get("done") is not True or reason not in ("length", "stop"):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_finish")
        usage = _usage(raw)
        if reason == "length":
            return LlmResponse(FinishReason.LIMIT, usage=usage), None, []

        message = raw.get("message")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or not isinstance(message.get("content", ""), str) or not isinstance(message.get("thinking", ""), str)):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_assistant_message")
        content = cast(str, message.get("content", ""))
        native_calls = message.get("tool_calls", [])
        if not isinstance(native_calls, list) or (native_calls and not tools_enabled):
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="unexpected_tool_calls")
        calls, pending = self._normalize_calls(native_calls)
        if not calls and not content.strip():
            raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="empty_assistant_message")
        finish = FinishReason.TOOL_CALLS if calls else FinishReason.STOP
        return LlmResponse(finish, content, tuple(calls), usage), deepcopy(message), pending

    def _normalize_calls(self, native_calls: list[JsonValue]) -> tuple[list[ToolCall], list[_PendingCall]]:
        calls = []
        pending = []
        native_ids = self._native_ids.copy()
        for native in native_calls:
            fn = native.get("function") if isinstance(native, dict) else None
            if not isinstance(fn, dict):
                raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_tool_call")
            name, arguments = fn.get("name"), fn.get("arguments")
            if (not isinstance(name, str) or not fullmatch(_ATOM, name) or not isinstance(arguments, dict)
                    or ("index" in fn and (type(fn["index"]) is not int or fn["index"] < 0))):
                raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_tool_call")
            native_id = native.get("id")
            if "id" in native:
                if not isinstance(native_id, str) or not fullmatch(_ATOM, native_id):
                    raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="invalid_native_call_id")
                if native_id in native_ids:
                    raise ProviderError(ProviderErrorCode.INVALID_RESPONSE, category="duplicate_native_call_id")
                native_ids.add(native_id)
            logical_id = f"call-{self._call_count + len(calls) + 1}"
            calls.append(ToolCall(logical_id, name, deepcopy(arguments)))
            pending.append(_PendingCall(logical_id, name, native_id))
        return calls, pending

    def close(self) -> None:
        self._closed = True
        self._conversation.close()
        self._history.clear()
        self._tools = []
        self._pending.clear()
        self._native_ids.clear()
        self._metadata = None
