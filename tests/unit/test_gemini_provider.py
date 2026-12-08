import json
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path

import pytest

from marketplace_agent.application.interfaces.llm import (
    ContinuationRef,
    FinishReason,
    LlmMessage,
    LlmRequest,
    ProviderError,
    ProviderStage,
    TokenUsage,
    ToolChoice,
    ToolDefinition,
    ToolResult,
)

httpx2 = pytest.importorskip("httpx2", reason="The Gemini extra is optional.")
pytest.importorskip("google.genai", reason="The Gemini extra is optional.")

from google.genai import types

from marketplace_agent.infrastructure.llm.gemini import GeminiProvider
from marketplace_agent.main import main

_FIXTURE = ToolDefinition("read_fixture", "Read test data.", {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"],
})
_START = LlmRequest(
    messages=(LlmMessage("user", "Read both values."),),
    system_instruction="Use the fixture values.",
    tools=(_FIXTURE,),
    tool_choice=ToolChoice.REQUIRED,
    timeout_seconds=1.25,
    max_output_tokens=200,
)
_PARTS = [
    {"text": "Looking up the values."},
    {"thought": True, "text": "Internal fixture thought.", "thoughtSignature": "c2lnLTE="},
    {"functionCall": {"id": "native-a", "name": "read_fixture", "args": {"code": "a"}},
     "thoughtSignature": "c2lnLTI="},
    {"functionCall": {"name": "read_fixture", "args": {"code": "b"}}},
]
_RESULTS = (
    ToolResult("call-1", "read_fixture", {"value": "a"}),
    ToolResult("call-2", "read_fixture", {"value": "b"}, is_error=True),
)


def _turn(parts: list[dict], finish_reason: str = "STOP") -> dict:
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish_reason}]}


class Exchange:
    def __init__(self, responses: tuple[httpx2.Response | Exception, ...]) -> None:
        self.responses = deque(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        assert self.responses, "Unexpected HTTP call or automatic retry."
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def provider_factory() -> Iterator[Callable[..., tuple[GeminiProvider, Exchange]]]:
    providers: list[GeminiProvider] = []

    def create(*responses: httpx2.Response | Exception) -> tuple[GeminiProvider, Exchange]:
        exchange = Exchange(responses)
        provider = GeminiProvider("fixture-model", "fixture-secret", transport=httpx2.MockTransport(exchange))
        providers.append(provider)
        return provider, exchange

    yield create
    for provider in providers:
        provider.close()


def test_gemini_round_trip_preserves_wire_order_signatures_and_native_ids(provider_factory) -> None:
    initial = _turn(_PARTS)
    initial["usageMetadata"] = {
        "promptTokenCount": 18, "candidatesTokenCount": 9, "totalTokenCount": 30,
        "cachedContentTokenCount": 2, "thoughtsTokenCount": 3,
    }
    provider, exchange = provider_factory(
        httpx2.Response(200, json=initial),
        httpx2.Response(200, json=_turn([{"text": "Done."}])),
    )
    first = provider.generate(_START)
    assert first.finish_reason is FinishReason.TOOL_CALLS
    assert first.text == "Looking up the values."
    assert first.usage == TokenUsage(18, 9, 30, 2, 3)
    assert [call.id for call in first.tool_calls] == ["call-1", "call-2"]
    assert first.tool_calls[0].arguments == {"code": "a"}
    first.tool_calls[0].arguments["code"] = "changed by the caller"

    final = provider.generate(LlmRequest(
        continuation=first.continuation, tool_results=tuple(reversed(_RESULTS)), tool_choice=ToolChoice.NONE,
    ))
    assert final.finish_reason is FinishReason.STOP and final.text == "Done."
    assert final.usage == TokenUsage()
    assert len(exchange.requests) == 2
    request, replay = (json.loads(sent.content) for sent in exchange.requests)
    assert request["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert request["generationConfig"]["maxOutputTokens"] == 200
    assert exchange.requests[0].extensions["timeout"]["read"] == 1.25
    assert replay["contents"][1] == {"role": "model", "parts": _PARTS}
    assert replay["contents"][2]["parts"] == [
        {"functionResponse": {"id": "native-a", "name": "read_fixture", "response": {"result": {"value": "a"}}}},
        {"functionResponse": {"name": "read_fixture", "response": {"error": {"value": "b"}}}},
    ]
    assert replay["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"

    with pytest.raises(ProviderError, match="invalid_request"):
        provider.generate(LlmRequest(continuation=first.continuation, tool_results=_RESULTS))
    assert len(exchange.requests) == 2


def test_sdk_receives_only_declarations_and_disables_execution(provider_factory, monkeypatch) -> None:
    from google.genai.models import Models

    original = Models.generate_content

    def capture(self, *, model, contents, config: types.GenerateContentConfig):
        assert config.automatic_function_calling.disable is True
        assert config.http_options.retry_options.attempts == 1
        assert config.http_options.timeout == 1250
        assert all(isinstance(tool, types.Tool) for tool in config.tools)
        assert all(tool.function_declarations for tool in config.tools)
        return original(self, model=model, contents=contents, config=config)

    monkeypatch.setattr(Models, "generate_content", capture)
    provider, exchange = provider_factory(httpx2.Response(200, json=_turn(_PARTS)))
    assert provider.generate(_START).tool_calls
    assert len(exchange.requests) == 1


@pytest.mark.parametrize("results", [
    (_RESULTS[0], _RESULTS[0]),
    (_RESULTS[0], ToolResult("unknown", "read_fixture", {})),
    (_RESULTS[0], ToolResult("call-2", "wrong_tool", {})),
    (_RESULTS[0],),
    (_RESULTS[0], ToolResult("call-2", "read_fixture", {"value": float("nan")})),
])
def test_invalid_tool_results_are_rejected_before_io(provider_factory, results) -> None:
    provider, exchange = provider_factory(httpx2.Response(200, json=_turn(_PARTS)))
    first = provider.generate(_START)
    with pytest.raises(ProviderError, match="invalid_request"):
        provider.generate(LlmRequest(continuation=first.continuation, tool_results=results))
    assert len(exchange.requests) == 1


def test_duplicate_native_ids_are_rejected(provider_factory) -> None:
    provider, exchange = provider_factory(httpx2.Response(200, json=_turn([_PARTS[2], _PARTS[2]])))
    with pytest.raises(ProviderError, match="invalid_response"):
        provider.generate(_START)
    assert len(exchange.requests) == 1


def test_context_is_isolated_and_can_be_released(provider_factory) -> None:
    provider_a, exchange_a = provider_factory(httpx2.Response(200, json=_turn(_PARTS)))
    provider_b, exchange_b = provider_factory(
        httpx2.Response(200, json=_turn(_PARTS)), httpx2.Response(200, json=_turn([{"text": "Done."}])),
    )
    turn_a, turn_b = provider_a.generate(_START), provider_b.generate(_START)
    for bad_ref in (turn_a.continuation, ContinuationRef(), None):
        with pytest.raises(ProviderError, match="invalid_request"):
            provider_b.generate(LlmRequest(continuation=bad_ref, tool_results=_RESULTS))

    provider_a.close()
    provider_a.close()
    assert provider_a._history == provider_a._pending_calls == []
    assert provider_a._client is None
    with pytest.raises(ProviderError, match="invalid_request"):
        provider_a.generate(LlmRequest(continuation=turn_a.continuation, tool_results=_RESULTS))
    assert len(exchange_a.requests) == len(exchange_b.requests) == 1
    assert provider_b.generate(LlmRequest(continuation=turn_b.continuation, tool_results=_RESULTS)).text == "Done."


@pytest.mark.parametrize(("status", "details", "code", "retryable"), [
    (400, [{"reason": "API_KEY_INVALID"}], "authentication", False),
    (401, [], "authentication", False),
    (403, [], "access_denied", False),
    (404, [], "unsupported_capability", False),
    (429, [], "rate_limit", True),
    (503, [], "unavailable", True),
    (504, [], "timeout", True),
])
def test_http_errors_are_sanitized_and_never_retried(
    provider_factory, status, details, code, retryable, caplog,
) -> None:
    provider, exchange = provider_factory(httpx2.Response(
        status, headers={"Retry-After": "9"} if status == 429 else {},
        json={"error": {"code": status, "message": "fixture-secret", "details": details}},
    ))
    with pytest.raises(ProviderError, match=f"^{code}$") as failure:
        provider.generate(_START)
    assert failure.value.retryable is retryable
    assert failure.value.retry_after_seconds == (9 if status == 429 else None)
    assert failure.value.__context__ is None
    assert "fixture-secret" not in caplog.text
    assert len(exchange.requests) == 1


def test_google_retry_info_is_preserved(provider_factory) -> None:
    provider, exchange = provider_factory(httpx2.Response(429, json={"error": {
        "code": 429, "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1.75s"}],
    }}))
    with pytest.raises(ProviderError, match="rate_limit") as failure:
        provider.generate(_START)
    assert failure.value.retry_after_seconds == 1.75
    assert len(exchange.requests) == 1


@pytest.mark.parametrize(("exception", "code"), [
    (httpx2.ReadTimeout("fixture-secret"), "timeout"),
    (httpx2.ConnectError("fixture-secret"), "unavailable"),
])
def test_transport_failure_is_not_retried(provider_factory, exception, code) -> None:
    provider, exchange = provider_factory(exception)
    with pytest.raises(ProviderError, match=f"^{code}$") as failure:
        provider.generate(_START)
    assert failure.value.retryable and failure.value.__context__ is None
    assert len(exchange.requests) == 1


@pytest.mark.parametrize("payload", [
    {},
    _turn([{"functionCall": {"name": "read_fixture", "args": ["not an object"]}}]),
    _turn([{"text": ""}]),
])
def test_malformed_sdk_responses_are_rejected(provider_factory, payload) -> None:
    provider, _ = provider_factory(httpx2.Response(200, json=payload))
    with pytest.raises(ProviderError, match="invalid_response") as failure:
        provider.generate(_START)
    assert failure.value.__context__ is None


@pytest.mark.parametrize(("payload", "reason"), [
    (_turn(_PARTS, "MAX_TOKENS"), FinishReason.LIMIT),
    ({"promptFeedback": {"blockReason": "SAFETY"}}, FinishReason.BLOCKED),
])
def test_blocked_or_truncated_responses_expose_no_tool_calls(provider_factory, payload, reason) -> None:
    provider, exchange = provider_factory(httpx2.Response(200, json=payload))
    response = provider.generate(_START)
    assert response.finish_reason is reason
    assert not response.tool_calls and response.continuation is None
    assert len(exchange.requests) == 1


def test_model_metadata_check_precedes_generation(provider_factory) -> None:
    provider, exchange = provider_factory(httpx2.Response(200, json={
        "name": "models/fixture-model", "supportedGenerationMethods": ["generateContent"],
    }))
    provider.verify_model(1.25)
    assert len(exchange.requests) == 1
    assert exchange.requests[0].method == "GET"
    assert exchange.requests[0].url.path.endswith("/models/fixture-model")


def test_model_without_generation_support_is_rejected(provider_factory) -> None:
    provider, _ = provider_factory(httpx2.Response(200, json={
        "name": "models/fixture-model", "supportedGenerationMethods": ["embedContent"],
    }))
    with pytest.raises(ProviderError, match="unsupported_capability"):
        provider.verify_model(1.25)


@pytest.mark.parametrize(("metadata", "outcome"), [
    ({"supportedGenerationMethods": ["generateContent"]}, "supported"),
    ({"supportedGenerationMethods": ["countTokens"]}, "unsupported"),
    ({"supportedGenerationMethods": []}, "unsupported"),
    ({"supportedGenerationMethods": None}, "unknown"),
    ({}, "unknown"),
])
def test_model_metadata_diagnoses_generation_capability(provider_factory, metadata, outcome):
    provider, exchange = provider_factory(httpx2.Response(200, json=metadata))
    if outcome == "supported":
        check = provider.verify_model(20)
    else:
        with pytest.raises(ProviderError, match="unsupported_capability") as failure:
            provider.verify_model(20)
        diagnostics = failure.value.diagnostic(ProviderStage.CONFIGURATION)
        assert diagnostics.stage == "capability_validation" and diagnostics.http_status is None
        check = diagnostics.capability
    assert check.required == "generateContent" and check.outcome == outcome
    assert [request.method for request in exchange.requests] == ["GET"]


@pytest.mark.parametrize(("status", "structured", "normalized", "retryable"), [
    (400, "INVALID_ARGUMENT", "invalid_request", False),
    (401, "UNAUTHENTICATED", "authentication", False),
    (403, "PERMISSION_DENIED", "access_denied", False),
    (404, "NOT_FOUND", "unsupported_capability", False),
    (429, "RESOURCE_EXHAUSTED", "rate_limit", True),
    (500, "INTERNAL", "unavailable", True),
    (503, "UNAVAILABLE", "unavailable", True),
    (504, "DEADLINE_EXCEEDED", "timeout", True),
])
@pytest.mark.parametrize("metadata", [True, False])
def test_sdk_failures_expose_http_status_and_stage(provider_factory, status, structured, normalized, retryable, metadata):
    request_id = "fc6917b5-7b11-4646-a944-0931f9927854"
    provider, exchange = provider_factory(httpx2.Response(
        status, json={"error": {"code": 999, "status": structured, "message": "private-provider-message"}},
        headers={"x-request-id": request_id, "retry-after": "7", "x-private": "sensitive-header"},
    ))
    with pytest.raises(ProviderError, match=f"^{normalized}$") as failure:
        if metadata:
            provider.verify_model(20)
        else:
            provider.generate(_START)
    diagnostic = failure.value.diagnostic(ProviderStage.CONFIGURATION)
    assert diagnostic.stage == ("metadata_lookup" if metadata else "initial_generation")
    assert diagnostic.category == "http_error"
    assert diagnostic.http_status == status and diagnostic.provider_status == structured
    assert diagnostic.request_id == request_id and diagnostic.retryable is retryable
    assert diagnostic.retry_after_seconds == 7
    assert (diagnostic.capability is not None) == metadata
    if metadata:
        assert diagnostic.capability.outcome == "unknown"
    serialized = json.dumps(asdict(diagnostic))
    for value in ("private-provider-message", "sensitive-header", "fixture-secret"):
        assert value not in serialized
    assert len(exchange.requests) == 1


@pytest.mark.parametrize(("error", "category"), [
    (httpx2.ConnectTimeout("private url"), "connect_timeout"),
    (httpx2.ReadTimeout("private url"), "read_timeout"),
    (httpx2.ConnectError("private url"), "transport_error"),
])
def test_transport_diagnostics_without_http_response(provider_factory, error, category):
    provider, exchange = provider_factory(error)
    with pytest.raises(ProviderError) as failure:
        provider.generate(_START)
    evidence = failure.value.diagnostic(ProviderStage.CONFIGURATION)
    assert evidence.category == category and evidence.stage == "initial_generation"
    assert evidence.http_status is evidence.provider_status is evidence.request_id is None
    assert "private url" not in json.dumps(asdict(evidence))
    assert len(exchange.requests) == 1


def test_untrusted_status_and_credential_shaped_request_ids_are_omitted(provider_factory):
    provider, _ = provider_factory(httpx2.Response(
        503, json={"error": {"status": "fixture-secret", "message": "raw message"}},
        headers={"x-goog-request-id": "https://example.invalid/?key=fixture-secret"},
    ))
    with pytest.raises(ProviderError) as failure:
        provider.verify_model(20)
    evidence = failure.value.diagnostic(ProviderStage.CONFIGURATION)
    assert evidence.provider_status is evidence.request_id is None
    assert evidence.http_status == 503


@pytest.mark.parametrize(("case", "stage"), [
    ("metadata-404", "metadata_lookup"),
    ("unknown-capability", "capability_validation"),
    ("initial-503", "initial_generation"),
    ("continuation-503", "continuation"),
])
def test_smoke_reports_effective_model_and_failure_stage_with_real_sdk(tmp_path, monkeypatch, capsys, case, stage):
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("LLM_PROVIDER=fake\nLLM_MODEL=gemini-2.5-flash-lite\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3-flash-preview")
    monkeypatch.setenv("GEMINI_API_KEY", "private-api-key")
    remote_503 = httpx2.Response(503, json={"error": {"status": "UNAVAILABLE", "message": "private-api-key"}})
    capability_ok = httpx2.Response(200, json={"supportedGenerationMethods": ["generateContent"]})
    replies = {
        "metadata-404": [httpx2.Response(404, json={"error": {"status": "NOT_FOUND"}})],
        "unknown-capability": [httpx2.Response(200, json={})],
        "initial-503": [capability_ok, remote_503],
        "continuation-503": [capability_ok, httpx2.Response(200, json=_turn([{"functionCall": {
            "name": "read_fixture", "args": {"code": "smoke"},
        }}])), remote_503],
    }[case]
    exchange = Exchange(tuple(replies))
    monkeypatch.setattr(
        "marketplace_agent.infrastructure.llm.gemini.GeminiProvider",
        lambda model, key: GeminiProvider(model, key, transport=httpx2.MockTransport(exchange)),
    )
    assert main(["provider-smoke", "--live"]) == 1
    capture = capsys.readouterr()
    assert "private-api-key" not in capture.out + capture.err
    report = json.loads(capture.err.splitlines()[-1])
    assert report["provider"] == "gemini" and report["model"] == "gemini-3-flash-preview"
    assert report["provider_source"] == report["model_source"] == "process_environment"
    assert report["diagnostic"]["stage"] == stage
    assert report["diagnostic"]["capability"]["outcome"] == ("supported" if stage.endswith("generation")
                                                             or stage == "continuation" else "unknown")
    assert all("gemini-3-flash-preview" in request.url.path for request in exchange.requests)
    assert len(exchange.requests) == len(replies)


def test_explicit_smoke_command_uses_three_requests_on_mock_transport(
    provider_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys,
) -> None:
    provider, exchange = provider_factory(
        httpx2.Response(200, json={"supportedGenerationMethods": ["generateContent"]}),
        httpx2.Response(200, json=_turn([{"functionCall": {
            "id": "native-1", "name": "read_fixture", "args": {"code": "smoke"},
        }}])),
        httpx2.Response(200, json=_turn([{"text": "violet-4242"}])),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "fixture-model")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-secret")
    monkeypatch.setattr("marketplace_agent.infrastructure.llm.gemini.GeminiProvider", lambda *_: provider)
    assert main(["provider-smoke", "--live"]) == 0
    assert capsys.readouterr().out == "Provider smoke passed (gemini).\n"
    assert [request.method for request in exchange.requests] == ["GET", "POST", "POST"]
    assert provider._client is None


def test_sdk_does_not_follow_redirects(provider_factory) -> None:
    provider, exchange = provider_factory(httpx2.Response(
        307, headers={"Location": "https://example.invalid/redirect"},
    ))
    with pytest.raises(ProviderError, match="invalid_request"):
        provider.generate(_START)
    assert len(exchange.requests) == 1
