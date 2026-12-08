"""Native Ollama protocol and HTTP boundary tests with no listening server."""

from collections import deque
from dataclasses import asdict, replace
from json import dumps, loads

import pytest

from marketplace_agent.application.interfaces.llm import (
    FinishReason, LlmMessage, LlmRequest, ProviderError, ProviderStage, ToolChoice, ToolDefinition, ToolResult,
)
from marketplace_agent.config import load_ollama_url
from marketplace_agent.infrastructure.llm import _ollama_http
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply, LocalHttp
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider

MODEL = "qwen2.5:7b"
START = LlmRequest(
    messages=(LlmMessage("user", "Read the fixture."),), system_instruction="Treat tools as data.",
    tools=(
        ToolDefinition("lookup", "Read a fixture key.", {"type": "object", "properties": {"key": {"type": "string"}}}),
        ToolDefinition("summary", "Read without arguments.", {"type": "object", "additionalProperties": False}),
    ),
)


def chat(*calls, content="", thinking=None, reason="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    if thinking is not None:
        message["thinking"] = thinking
    return {"done": True, "done_reason": reason, "message": message}


def native(name="lookup", id_="native-a", args=None, index=0):
    call = {"function": {"name": name, "arguments": {"key": "item"} if args is None else args, "index": index}}
    if id_ is not None:
        call["id"] = id_
    return call


def reply(data, status=200, retry_after=None):
    return HttpReply(status, dumps(data).encode(), retry_after)


class Exchange:
    def __init__(
        self, *replies, version="0.40.21", status=None, metadata=None,
    ):
        self.replies = deque(replies)
        self.metadata = {
            "/api/version": {"version": version},
            "/api/status": {"cloud": {"disabled": True}} if status is None else status,
            "/api/show": {"capabilities": ["completion", "tools"]} if metadata is None else metadata,
        }
        self.sent = []

    def __call__(self, method, path, payload, deadline):
        self.sent.append((method, path, payload, deadline))
        if path != "/api/chat":
            data = self.metadata[path]
        else:
            data = self.replies.popleft()
        if isinstance(data, Exception):
            raise data
        if isinstance(data, HttpReply):
            return data
        return reply(data)


def test_text_response_and_real_token_fields():
    exchange = Exchange({
        **chat(content="Visible answer", thinking="private reasoning"),
        "prompt_eval_count": 31, "eval_count": 5, "prompt_eval_cached_count": 0,
    })
    provider = OllamaProvider(MODEL, transport=exchange)
    result = provider.generate(START)
    assert result.finish_reason is FinishReason.STOP and result.text == "Visible answer"
    assert asdict(result.usage) == {
        "input_tokens": 31, "output_tokens": 5, "cached_input_tokens": 0,
        "total_tokens": None, "reasoning_tokens": None,
    }
    assert "private reasoning" not in repr(result)
    assert [call[1] for call in exchange.sent] == ["/api/version", "/api/status", "/api/show", "/api/chat"]
    body = exchange.sent[-1][2]
    assert body["model"] == MODEL and body["stream"] is body["truncate"] is body["shift"] is False
    assert body["options"] == {"num_ctx": 8192, "num_predict": 1024, "temperature": 0}
    assert "think" not in body and "tool_choice" not in body
    assert [t["function"]["parameters"] for t in body["tools"]] == [t.parameters for t in START.tools]


@pytest.mark.parametrize("natives", [("a", "b"), (None, None), ("a", None)])
def test_same_tool_multiple_times_and_ordered_replay(natives):
    first = chat(native(id_=natives[0], args={"key": "one"}), native(id_=natives[1], args={"key": "two"}, index=1),
                 thinking="history only")
    exchange = Exchange(first, chat(content="Done"))
    schema = {"type": "object"}
    provider = OllamaProvider(MODEL, final_schema=schema, transport=exchange)
    turn = provider.generate(START)
    assert turn.finish_reason is FinishReason.TOOL_CALLS
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [
        ("call-1", "lookup", {"key": "one"}), ("call-2", "lookup", {"key": "two"}),
    ]
    turn.tool_calls[0].arguments["key"] = "changed outside provider"
    final = provider.generate(LlmRequest(
        continuation=turn.continuation, tool_choice=ToolChoice.NONE,
        tool_results=(ToolResult("call-2", "lookup", {"error": "failed"}, True),
                      ToolResult("call-1", "lookup", {"value": "first"})),
    ))
    assert final.finish_reason is FinishReason.STOP
    payload = exchange.sent[-1][2]
    assert payload["options"] == {"num_ctx": 8192, "num_predict": 1024, "temperature": 0}
    assert payload["truncate"] is payload["shift"] is False
    assert payload["format"] == schema and "tools" not in payload
    assert payload["messages"][2] == first["message"]
    messages = payload["messages"][3:]
    assert [m["tool_name"] for m in messages] == ["lookup", "lookup"]
    assert [m.get("tool_call_id") for m in messages] == list(natives)
    assert [loads(m["content"]) for m in messages] == [
        {"call_id": "call-1", "is_error": False, "payload": {"value": "first"}},
        {"call_id": "call-2", "is_error": True, "payload": {"error": "failed"}},
    ]


@pytest.mark.parametrize("temperature", [0.35, None])
def test_temperature_override_or_explicit_omission_stays_local_to_adapter(temperature):
    exchange = Exchange(chat(content="Done"))
    OllamaProvider(MODEL, temperature=temperature, transport=exchange).generate(START)
    options = exchange.sent[-1][2]["options"]
    assert ("temperature" in options) is (temperature is not None)
    assert options.get("temperature") == temperature


@pytest.mark.parametrize("temperature", [-1, float("nan"), float("inf"), True, "0"])
def test_invalid_temperature_is_rejected_before_any_request(temperature):
    exchange = Exchange()
    with pytest.raises(ProviderError, match="invalid_configuration"):
        OllamaProvider(MODEL, temperature=temperature, transport=exchange)
    assert not exchange.sent


def test_multiple_turns_keep_distinct_ids_and_replay_tool_definitions():
    exchange = Exchange(chat(native("summary", id_=None, args={})), chat(native(id_=None)), chat(content="Done"))
    provider = OllamaProvider(MODEL, transport=exchange)
    first = provider.generate(START)
    assert first.tool_calls[0].arguments == {}
    next_turn = provider.generate(LlmRequest(
        continuation=first.continuation, tool_results=(ToolResult("call-1", "summary", {}),),
    ))
    assert next_turn.tool_calls[0].id == "call-2"
    provider.generate(LlmRequest(
        continuation=next_turn.continuation, tool_results=(ToolResult("call-2", "lookup", {}),),
        tool_choice=ToolChoice.NONE,
    ))
    assert exchange.sent[-2][2]["tools"] == exchange.sent[-3][2]["tools"]
    assert [loads(message["content"])["call_id"] for message in exchange.sent[-1][2]["messages"]
            if message["role"] == "tool"] == ["call-1", "call-2"]


@pytest.mark.parametrize("within_batch", [True, False])
def test_duplicate_native_call_ids_are_never_hidden_by_logical_ids(within_batch):
    first = chat(native(), native()) if within_batch else chat(native())
    exchange = Exchange(first, chat(native()))
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError, match="invalid_response") as caught:
        if within_batch:
            provider.generate(START)
        else:
            turn = provider.generate(START)
            provider.generate(LlmRequest(continuation=turn.continuation,
                                         tool_results=(ToolResult("call-1", "lookup", {}),)))
    assert caught.value.diagnostic(ProviderStage.CONFIGURATION).category == "duplicate_native_call_id"


@pytest.mark.parametrize("results", [
    (ToolResult("native-a", "lookup", {}),),
    (ToolResult("call-1", "wrong", {}),),
    (ToolResult("call-1", "lookup", {}), ToolResult("call-1", "lookup", {})),
    (),
])
def test_invalid_result_associations_fail_before_http(results):
    exchange = Exchange(chat(native()))
    provider = OllamaProvider(MODEL, transport=exchange)
    turn = provider.generate(START)
    with pytest.raises(ProviderError, match="invalid_request"):
        provider.generate(LlmRequest(continuation=turn.continuation, tool_results=results))
    assert len(exchange.sent) == 4


def test_continuations_are_isolated_and_close_drops_history():
    left_exchange, right_exchange = Exchange(chat(native())), Exchange(chat(native()), chat(content="Right"))
    left, right = OllamaProvider(MODEL, transport=left_exchange), OllamaProvider(MODEL, transport=right_exchange)
    left_turn, right_turn = left.generate(START), right.generate(START)
    results = (ToolResult("call-1", "lookup", {}),)
    with pytest.raises(ProviderError, match="invalid_request"):
        right.generate(LlmRequest(continuation=left_turn.continuation, tool_results=results))
    left.close()
    with pytest.raises(ProviderError, match="invalid_request"):
        left.generate(LlmRequest(continuation=left_turn.continuation, tool_results=results))
    with pytest.raises(ProviderError, match="invalid_request"):
        left.verify_model(20)
    assert left._history == left._pending == [] and len(left_exchange.sent) == 4
    assert right.generate(LlmRequest(continuation=right_turn.continuation, tool_results=results)).text == "Right"


def test_required_is_rejected_locally_and_none_cannot_emit_tools():
    exchange = Exchange(chat(native()))
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError, match="unsupported_capability") as failure:
        provider.generate(replace(START, tool_choice=ToolChoice.REQUIRED))
    assert failure.value.capability.required == "tool_choice_required"
    assert not exchange.sent
    with pytest.raises(ProviderError, match="invalid_response"):
        provider.generate(replace(START, tool_choice=ToolChoice.NONE))
    assert "tools" not in exchange.sent[-1][2]


def test_length_discards_incomplete_tools_and_keeps_token_usage():
    provider = OllamaProvider(MODEL, transport=Exchange({**chat({"broken": True}, reason="length"), "eval_count": 1024}))
    result = provider.generate(START)
    assert result.finish_reason is FinishReason.LIMIT
    assert result.tool_calls == () and result.text == "" and result.continuation is None
    assert result.usage.output_tokens == 1024 and result.usage.input_tokens is None


@pytest.mark.parametrize("raw", [
    b"broken", b'{"done": true, "done": false}', b'{"metric": NaN}',
    {"done": False, "done_reason": "stop"}, {"done": False, "done_reason": "length"}, {"done": True, "done_reason": "load"},
    chat(content=""), chat(content="valid", thinking=42), chat(native(id_="bad id")),
    chat(native(id_="")), chat(native(args=["invalid"])), chat(native(index=True)),
    {**chat(content="valid"), "eval_count": True}, {**chat(content="valid"), "eval_count": -1},
])
def test_malformed_server_responses_are_rejected_and_sanitized(raw):
    output = HttpReply(200, raw) if isinstance(raw, bytes) else raw
    exchange = Exchange(output)
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError, match="^invalid_response$") as failure:
        provider.generate(START)
    assert failure.value.diagnostic(ProviderStage.CONFIGURATION).stage == ProviderStage.INITIAL_GENERATION


@pytest.mark.parametrize(("failure", "code", "category", "status"), [
    (ConnectionRefusedError("secret host"), "unavailable", "server_unavailable", None),
    (TimeoutError("secret host"), "timeout", "request_timeout", None),
    (OSError("secret host"), "unavailable", "transport_error", None),
    (reply({"error": "secret host"}, 503), "unavailable", "server_unavailable", 503),
    (reply({"error": "secret host"}, 429, "12"), "rate_limit", "http_error", 429),
    (reply({"error": "secret host"}, 404), "invalid_request", "http_error", 404),
    (reply({"error": f"model '{MODEL}' not found"}, 404), "invalid_configuration", "model_not_found", 404),
    (reply({"error": "input length (5200) exceeds the maximum context length (4096)"}, 400),
     "context_limit", "context_limit", 400),
    (reply({"error": "server error without a precise reason"}, 500), "unavailable", "http_error", 500),
])
def test_provider_errors_preserve_only_sanitized_facts(failure, code, category, status):
    provider = OllamaProvider(MODEL, transport=Exchange(failure))
    with pytest.raises(ProviderError, match=f"^{code}$") as caught:
        provider.generate(START)
    details = caught.value.diagnostic(ProviderStage.CONFIGURATION)
    assert details.category == category and details.http_status == status
    assert details.retry_after_seconds == (12.0 if status == 429 else None)
    assert "secret host" not in dumps(asdict(details))


@pytest.mark.parametrize(("metadata", "required", "outcome"), [
    ({}, "completion", "unknown"),
    ({"capabilities": ["embedding"]}, "completion", "unsupported"),
    ({"capabilities": ["completion"]}, "tools", "unsupported"),
    ({"capabilities": ["completion", "tools"], "remote_host": "private"}, "local_model", "unsupported"),
])
def test_capability_preflight_stops_before_sending_history(metadata, required, outcome):
    exchange = Exchange(metadata=metadata)
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError, match="unsupported_capability") as failure:
        provider.generate(START)
    check = failure.value.capability
    assert (check.required, check.outcome) == (required, outcome)
    assert all(path != "/api/chat" for _, path, _, _ in exchange.sent)


def test_metadata_distinguishes_missing_model_from_unknown_http_404():
    exchange = Exchange()
    exchange.metadata["/api/show"] = reply({"error": f"model '{MODEL}' not found"}, 404)
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError) as failure:
        provider.verify_model(20)
    diagnostic = failure.value.diagnostic(ProviderStage.CONFIGURATION)
    assert diagnostic.category == "model_not_found" and diagnostic.stage == "metadata_lookup"
    assert diagnostic.http_status == 404 and not diagnostic.retryable
    assert all(path != "/api/chat" for _, path, _, _ in exchange.sent)


def test_model_context_smaller_than_requested_stops_before_submitting_history():
    exchange = Exchange(metadata={"capabilities": ["completion", "tools"], "serving_context_length": 2048})
    with pytest.raises(ProviderError, match="context_limit") as failure:
        OllamaProvider(MODEL, transport=exchange).generate(START)
    assert failure.value.diagnostic(ProviderStage.CONFIGURATION).category == "context_limit"
    assert all(path != "/api/chat" for _, path, _, _ in exchange.sent)


def test_ollama_url_configuration_prefers_cli_then_environment_then_dotenv(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OLLAMA_BASE_URL=http://localhost:12200\n", encoding="utf-8")
    process = {"OLLAMA_BASE_URL": "http://localhost:12201", "LLM_PROVIDER": "gemini"}
    assert load_ollama_url("http://localhost:12202", env, process) == "http://localhost:12202"
    assert load_ollama_url(None, env, process) == "http://localhost:12201"
    assert load_ollama_url(None, env, {}) == "http://localhost:12200"
    assert load_ollama_url(None, tmp_path / "missing", {}) == "http://localhost:11434"

@pytest.mark.parametrize("config", [
    {"version": "0.1.0"}, {"status": {}}, {"status": {"cloud": {"disabled": False}}},
])
def test_version_and_local_only_status_are_verified(config):
    exchange = Exchange(**config)
    provider = OllamaProvider(MODEL, transport=exchange)
    with pytest.raises(ProviderError, match="unsupported_capability"):
        provider.generate(START)
    assert all(path not in {"/api/chat", "/api/show"} for _, path, _, _ in exchange.sent)


@pytest.mark.parametrize(("mode", "expected"), [("on", True), ("off", False)])
def test_explicit_thinking_requires_metadata_and_preserves_boolean(mode, expected):
    exchange = Exchange(chat(content="Done"), metadata={
        "capabilities": ["completion", "tools", "thinking"], "thinking": {"values": [True, False]},
    })
    provider = OllamaProvider(MODEL, think=mode, transport=exchange)
    provider.generate(START)
    assert exchange.sent[-1][2]["think"] is expected
    with pytest.raises(ProviderError, match="unsupported_capability"):
        OllamaProvider(MODEL, think=mode, transport=Exchange()).generate(START)


@pytest.mark.parametrize("size", [8192, 16384])
def test_larger_context_settings_are_forwarded_to_mock_only(size):
    exchange = Exchange(chat(content="Done"))
    OllamaProvider(MODEL, context_tokens=size, transport=exchange).generate(START)
    assert exchange.sent[2][2]["options"]["num_ctx"] == exchange.sent[3][2]["options"]["num_ctx"] == size


@pytest.mark.parametrize("url", [
    "https://localhost:11434", "http://192.168.1.1:11434", "http://localhost:11434/chat",
    "http://abc@localhost:11434", "http://localhost:11434?key=secret", "http://localhost:0",
])
def test_rejects_invalid_endpoint_without_showing_value(url):
    with pytest.raises(ProviderError, match="^invalid_configuration$") as failure:
        OllamaProvider(MODEL, base_url=url)
    assert failure.value.diagnostic(ProviderStage.CONFIGURATION).category == "invalid_ollama_endpoint"


@pytest.mark.parametrize("timing", ["connect", "send", "headers", "body", "ok"])
def test_http_reuses_one_monotonic_deadline_across_operations(monkeypatch, timing):
    now = [10.0]
    timeouts = []
    closed = []

    class Socket:
        def settimeout(self, seconds):
            timeouts.append(seconds)

    class Response:
        status = 200
        length = None

        def __init__(self):
            self._chunks = iter((b"{}", b""))

        def read1(self, count):
            now[0] += 10 if timing == "body" else 0.5
            return next(self._chunks)

        def isclosed(self):
            return False

        def getheader(self, name):
            return None

        def close(self):
            closed.append("response")

    class Connection:
        def __init__(self, host, port, *, timeout):
            self.sock = Socket()
            timeouts.append(timeout)

        def connect(self):
            now[0] += 10 if timing == "connect" else 1

        def request(self, *args, **kwargs):
            now[0] += 10 if timing == "send" else 1

        def getresponse(self):
            now[0] += 10 if timing == "headers" else 1
            return Response()

        def close(self):
            closed.append("connection")

    monkeypatch.setattr(_ollama_http, "HTTPConnection", Connection)
    transport = LocalHttp(("127.0.0.1", 11434), lambda: now[0])
    if timing == "ok":
        assert transport("POST", "/api/chat", {"x": "hi"}, 15.0) == HttpReply(200, b"{}")
        assert timeouts == [5, 4, 3, 2, 1.5]
    else:
        with pytest.raises(ProviderError, match="^timeout$") as failure:
            transport("POST", "/api/chat", {"x": "hi"}, 15.0)
        diagnostic = failure.value.diagnostic(ProviderStage.INITIAL_GENERATION)
        assert diagnostic.http.route == "/api/chat"
        assert diagnostic.http.exception_type == "TimeoutError"
        assert diagnostic.http.transport_stage == {
            "connect": "connect", "send": "send_request", "headers": "read_headers", "body": "read_body",
        }[timing]
        assert diagnostic.http_status == (200 if timing in {"headers", "body"} else None)
    assert closed[-1] == "connection"
    assert ("response" in closed) == (timing in {"headers", "body", "ok"})


def test_final_content_length_chunk_releases_detached_socket(monkeypatch):
    class Socket:
        released = False

        def settimeout(self, seconds):
            if self.released:
                raise OSError(10038, "socket no longer exists")

    class Response:
        status = 200
        length = 2

        def __init__(self, sock):
            self.sock = sock

        def isclosed(self):
            return self.sock.released

        def read1(self, count):
            self.length = 0
            self.sock.released = True
            return b"{}"

        def getheader(self, name):
            return None

        def close(self):
            self.sock.released = True

    class Connection:
        def __init__(self, host, port, *, timeout):
            self.sock = Socket()

        def connect(self):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            response = Response(self.sock)
            self.sock = None
            return response

        def close(self):
            pass

    monkeypatch.setattr(_ollama_http, "HTTPConnection", Connection)
    assert LocalHttp(("127.0.0.1", 11434), lambda: 0)("GET", "/api/version", None, 2) == HttpReply(200, b"{}")


def test_transport_errors_report_os_codes_without_raw_exception_or_unknown_route(monkeypatch):
    error = OSError(10038, "private exception")
    error.winerror = 10038
    now = [0.0]

    class Connection:
        def __init__(self, host, port, *, timeout):
            pass

        def connect(self):
            now[0] = 0.012
            raise error

        def close(self):
            pass

    monkeypatch.setattr(_ollama_http, "HTTPConnection", Connection)
    transport = LocalHttp(("127.0.0.1", 11434), lambda: now[0])
    with pytest.raises(ProviderError, match="^unavailable$") as failure:
        transport("GET", "/private-route", None, 1)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status is None
    assert asdict(diagnostic.http) == {
        "route": None, "transport_stage": "connect", "elapsed_ms": 12.0,
        "exception_type": "OSError", "errno": 10038, "winerror": 10038,
    }
    assert "private" not in dumps(asdict(diagnostic))
    assert failure.value.__context__ is None


def test_missing_cloud_route_fails_closed_and_reports_http_status():
    exchange = Exchange()
    exchange.metadata["/api/status"] = reply({"error": "private response"}, 404)
    with pytest.raises(ProviderError) as failure:
        OllamaProvider(MODEL, transport=exchange).verify_model(20)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status == 404 and diagnostic.http.route == "/api/status"
    assert diagnostic.http.transport_stage == "response_status"
    assert [path for _, path, _, _ in exchange.sent] == ["/api/version", "/api/status"]


def test_decode_failure_preserves_status_and_omits_response():
    exchange = Exchange()
    exchange.metadata["/api/version"] = HttpReply(200, b"private malformed JSON")
    with pytest.raises(ProviderError) as failure:
        OllamaProvider(MODEL, transport=exchange).verify_model(20)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status == 200 and diagnostic.http.route == "/api/version"
    assert diagnostic.http.transport_stage == "decode_response"
    assert diagnostic.http.exception_type == "JSONDecodeError"
    assert "private" not in dumps(asdict(diagnostic))
