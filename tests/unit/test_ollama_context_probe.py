"""Validate the manual probe using the real adapter and scripted HTTP replies."""

from json import dumps, loads
from re import findall

import pytest

from marketplace_agent.diagnostics import ollama_context as probe
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider


def _reply(body, status=200):
    return HttpReply(status, dumps(body).encode())


def _completion(text, reason="stop"):
    return _reply({
        "done": True, "done_reason": reason, "message": {"role": "assistant", "content": text},
        "prompt_eval_count": 120, "eval_count": 32,
    })


class Fixture:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []
        self.markers = {}

    def __call__(self, method, path, payload, deadline):
        self.calls.append((method, path, payload))
        if path != "/api/chat":
            return _reply({
                "/api/version": {"version": "0.40.21"},
                "/api/status": {"cloud": {"disabled": True, "source": "env"}},
                "/api/show": {"capabilities": ["completion", "tools"]},
            }[path])

        messages = payload["messages"]
        self.markers = {
            key.lower(): value for message in messages
            for key, value in findall(r"(?m)^(EARLY|MIDDLE|LATE)=([a-f0-9]{16})$", message["content"])
        }
        if len(messages) == 2:
            if self.outcome == "early_error":
                return _reply({"error": "input length exceeds maximum context length"}, 400)
            return _completion("READY")
        if isinstance(self.outcome, HttpReply):
            return self.outcome
        if self.outcome == "rejected":
            return _reply({"error": "input length exceeds maximum context length"}, 400)
        if self.outcome == "length":
            return _completion("partial-private-output", reason="length")
        if self.outcome == "timeout":
            raise TimeoutError("private transport message")
        if self.outcome == "generic_error":
            return _reply({"error": "private server failure"}, 500)
        if self.outcome == "invalid_json":
            return _completion("private invalid JSON")

        markers = self.markers.copy()
        if self.outcome == "missing_prefix":
            markers["early"] = markers["middle"] = "MISSING"
        return _completion(dumps(markers))


def _run(*outcomes, context_tokens=8192):
    exchanges = [Fixture(outcome) for outcome in outcomes]
    waiting = iter(exchanges)

    def provider():
        return OllamaProvider("qwen2.5:7b", context_tokens=context_tokens, final_schema=probe._FINAL_SCHEMA,
                              transport=next(waiting))

    report = probe.run_probe(provider, context_tokens=context_tokens)
    return report, exchanges


@pytest.mark.parametrize("context_tokens", [4096, 8192])
def test_scaled_history_and_real_adapter_continuation(context_tokens):
    report, exchanges = _run("intact", "rejected", context_tokens=context_tokens)
    assert report["verdict"] == "passed"
    assert report["cases"][0]["markers_matched"] == {"early": True, "middle": True, "late": True}
    assert report["context_tokens"] == context_tokens and report["temperature"] == 0
    assert [case["planned_filler_words"] for case in report["cases"]] == [64, context_tokens * 2]
    assert [case["outcome"] for case in report["cases"]] == ["markers_preserved", "context_rejected"]
    assert report["cases"][-1]["turns"][-1]["diagnostic"]["http_status"] == 400
    for fixture, padding in zip(exchanges, (64, context_tokens * 2), strict=True):
        assert [path for _, path, _ in fixture.calls] == [
            "/api/version", "/api/status", "/api/show", "/api/chat", "/api/chat",
        ]
        first, last = (entry[2] for entry in fixture.calls[-2:])
        assert first["model"] == last["model"] == "qwen2.5:7b"
        assert first["options"] == last["options"] == {"num_ctx": context_tokens, "num_predict": 1024, "temperature": 0}
        assert first["truncate"] is first["shift"] is last["truncate"] is last["shift"] is False
        assert "think" not in first and "think" not in last
        assert last["messages"][:3] == [*first["messages"], {"role": "assistant", "content": "READY"}]
        assert "EARLY=" not in "".join(message["content"] for message in last["messages"][3:])
        assert sum(message["content"].count("record ") for message in last["messages"][3:]) == padding + 8
        assert "format" not in first and last["format"] == probe._FINAL_SCHEMA
        assert all(marker not in dumps(report) and marker not in dumps(last["format"])
                   for marker in fixture.markers.values())
    assert exchanges[0].markers.keys() == exchanges[1].markers.keys()
    assert set(exchanges[0].markers.values()).isdisjoint(exchanges[1].markers.values())


@pytest.mark.parametrize(("fixture", "outcome", "verdict"), [
    ("missing_prefix", "suspected_silent_truncation", "failed"),
    ("intact", "oversized_input_accepted", "failed"),
    ("invalid_json", "oversized_input_accepted", "failed"),
    ("length", "generation_limit", "inconclusive"),
    ("timeout", "timeout", "inconclusive"),
    ("generic_error", "unavailable", "inconclusive"),
    ("early_error", "context_rejected", "inconclusive"),
])
def test_outcomes_use_explicit_rejection_and_marker_recall_not_token_count(fixture, outcome, verdict):
    report, _ = _run("intact", fixture)
    assert report["verdict"] == verdict and report["cases"][-1]["outcome"] == outcome
    assert "private" not in dumps(report)
    if fixture == "missing_prefix":
        assert report["cases"][-1]["markers_matched"] == {"early": False, "middle": False, "late": True}
        assert report["cases"][-1]["turns"][-1]["reported_tokens"]["input_tokens"] == 120


@pytest.mark.parametrize("message", [
    "the prompt is longer than the context length currently available to the model; "
    "shorten the prompt, adjust the context length in settings, or use a model with a longer context length",
    "request (8613 tokens) exceeds the available context size (4096 tokens), try increasing it",
    "input (8613 tokens) is larger than the max context size (4096 tokens). skipping",
], ids=["ollama", "runner-generating", "runner-no-generation"])
def test_documents_explicit_context_rejection_from_pinned_sources(message):
    report, _ = _run("intact", _reply({"error": message}, 400))
    assert report["verdict"] == "passed"
    turn = report["cases"][-1]["turns"][-1]
    assert turn["outcome"] == "context_rejected" and turn["stage"] == "continuation"
    assert turn["diagnostic"]["category"] == "context_limit"
    assert turn["diagnostic"]["http_status"] == 400
    assert message not in dumps(report)


@pytest.mark.parametrize(("reply", "exception_type"), [
    (_reply({"error": "bad request"}, 400), None),
    (_reply({"error": "top_logprobs must be between 0 and 20"}, 400), None),
    (HttpReply(400, b'{"error":"private raw text"'), "JSONDecodeError"),
    (_reply({"error": {"message": "input length exceeds maximum context length"}}, 400), None),
    (_reply({"error": "invalid parameter: context length must be positive"}, 400), None),
    (_reply({"error": "request (8613 tokens) exceeds the available context size (4096 tokens), try increasing it "
                      "(unrecognized suffix)"}, 400), None),
    (_reply({"error": "request (8613 tokens) exceeds the available context size (4096 tokens), try increasing it"},
            408), None),
], ids=["generic", "invalid-logprobs", "malformed-json", "invalid-error-field", "unknown-context-message",
        "near-match", "http-timeout"])
def test_other_http_errors_cannot_approve_the_probe(reply, exception_type):
    report, _ = _run("intact", reply)
    assert report["verdict"] == "inconclusive"
    diagnostic = report["cases"][-1]["turns"][-1]["diagnostic"]
    assert diagnostic["error_code"] == ("timeout" if reply.status == 408 else "invalid_request")
    assert diagnostic["category"] == ("request_timeout" if reply.status == 408 else "http_error")
    assert diagnostic["http_status"] == reply.status
    assert diagnostic["http"]["exception_type"] == exception_type
    assert "private raw text" not in dumps(report)


def test_control_failure_does_not_start_overflow():
    report, _ = _run("missing_prefix")
    assert report["verdict"] == "inconclusive"
    assert [case["outcome"] for case in report["cases"]] == ["control_marker_check_failed"]


@pytest.mark.parametrize("args", [[], ["--inspect-error"]])
def test_probe_requires_explicit_live_opt_in(monkeypatch, args):
    def forbidden(*args, **kwargs):
        pytest.fail("The provider must not be constructed without explicit opt-in.")

    monkeypatch.setattr(probe, "OllamaProvider", forbidden)
    with pytest.raises(SystemExit) as failure:
        probe.main(args)
    assert failure.value.code == 2


def test_manual_entry_point_reports_sanitized_summary(monkeypatch, capsys):
    adapter = OllamaProvider
    pending = iter((Fixture("intact"), Fixture("rejected")))
    monkeypatch.setattr(probe, "OllamaProvider", lambda model, transport, **options: adapter(
        model, **options, transport=next(pending),
    ))
    assert probe.main(["--live"]) == 0
    captured = capsys.readouterr()
    report = loads(captured.out)
    assert report["verdict"] == "passed"
    assert report["timeout_seconds"] == 20 and report["thinking"] == "auto"
    assert report["context_tokens"] == 8192 and report["temperature"] == 0
    assert "Remember each value" not in captured.out and captured.err == ""


def test_manual_probe_expands_context_and_output_only_when_requested(monkeypatch, capsys):
    fixture = Fixture("missing_prefix")
    monkeypatch.setattr(probe, "OllamaProvider", lambda model, transport, **options: OllamaProvider(
        model, **options, transport=fixture,
    ))
    assert probe.main(["--live", "--context-tokens", "32768", "--max-output-tokens", "8192", "--timeout-seconds", "300"]) == 2
    report = loads(capsys.readouterr().out)
    assert report["context_tokens"] == 32768 and report["output_tokens"] == 8192 and report["timeout_seconds"] == 300
    assert fixture.calls[-1][2]["options"] == {"num_ctx": 32768, "num_predict": 8192, "temperature": 0}


def test_manual_error_inspection_prints_only_the_error_field_to_stderr(monkeypatch, capsys, tmp_path):
    message = "synthetic daemon diagnostic"
    pending = iter((Fixture("intact"), Fixture(_reply({"error": message, "other": "private-body-field"}, 400))))
    active = None

    def exchange(method, path, payload, deadline):
        nonlocal active
        if path == "/api/version":
            active = next(pending)
        return active(method, path, payload, deadline)

    monkeypatch.setattr(probe, "LocalHttp", lambda address: exchange)
    monkeypatch.chdir(tmp_path)
    assert probe.main(["--live", "--inspect-error"]) == 2
    captured = capsys.readouterr()
    assert loads(captured.err) == {"route": "/api/chat", "http_status": 400, "error_message": message}
    assert loads(captured.out)["verdict"] == "inconclusive"
    assert message not in captured.out and "private-body-field" not in captured.err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("body", [
    b'{"error":"prefix deadbeefdeadbeef"}',
    b'{"error":"prefix Synthetic filler record 3"}',
    b'{"error":"prefix\\nnew line"}',
    b'{"error":"' + b'x' * 513 + b'"}',
    b'{"error":"{\\"body\\":true}"}',
    b'{"error":"first","error":"second"}',
])
def test_manual_inspection_withholds_echoes_and_unsafe_error_shapes(body):
    assert probe._inspection_message(body, {"messages": [{"content": "EARLY=deadbeefdeadbeef\nReply."}]}) is None
