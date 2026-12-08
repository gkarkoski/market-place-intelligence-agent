from pathlib import Path

import pytest

from marketplace_agent.application.interfaces.llm import ProviderStage
from marketplace_agent.diagnostics.ollama_limit import OllamaLimitDiagnostics

_RUN_ID = "a" * 32


def test_limited_reply_distinguishes_malformed_and_missing_fields_without_exposure():
    diagnostic = OllamaLimitDiagnostics(capture_text=False)
    diagnostic.observe(ProviderStage.INITIAL_GENERATION, {
        "done_reason": "length", "done": False, "eval_count": True, "eval_duration": -1,
        "message": {"role": "assistant", "content": '{"test": invalid}', "thinking": ["hidden"], "tool_calls": {}},
    })
    report = diagnostic.report(_RUN_ID)
    limited = report["limited_reply"]
    assert limited["done"] is False
    assert limited["thinking"]["state"] == limited["tool_calls"]["state"] == "unexpected_type"
    assert limited["text_signals"]["json_status"] == "invalid_json_candidate"
    assert set(limited["reported_tokens"].values()) == {None}
    assert set(limited["reported_durations_ms"].values()) == {None}
    assert limited["generation_tokens_per_second"] is None and "hidden" not in repr(report)


@pytest.mark.parametrize("text", ["Generated API_KEY: do-not-write-this", "<think>partial reasoning", "Use a@private.example"])
def test_sensitive_or_inline_thinking_excerpt_is_withheld(tmp_path, monkeypatch, text):
    monkeypatch.chdir(tmp_path)
    Path(".gitignore").write_text("/data/diagnostics/\n", encoding="utf-8")
    diagnostic = OllamaLimitDiagnostics(capture_text=True)
    diagnostic.observe(ProviderStage.CONTINUATION, {
        "done_reason": "length", "done": True, "message": {"role": "assistant", "content": text},
    })
    report = diagnostic.report(_RUN_ID)
    assert report["text_capture"] == {"status": "withheld_by_filter"}
    assert text not in repr(report) and not Path("data/diagnostics").exists()


def test_capture_refuses_unprotected_or_occupied_destination_without_exposing_content(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    diagnostic = OllamaLimitDiagnostics(capture_text=True)
    content = "Synthetic text."
    diagnostic.observe(ProviderStage.CONTINUATION, {
        "done_reason": "length", "done": True, "message": {"role": "assistant", "content": content},
    })
    Path(".gitignore").write_text("/other/\n", encoding="utf-8")
    assert diagnostic.report(_RUN_ID)["text_capture"] == {"status": "unprotected_destination"}
    Path(".gitignore").write_text("/data/diagnostics/\n", encoding="utf-8")
    existing = Path(f"data/diagnostics/ollama-limit-{_RUN_ID}.json")
    existing.parent.mkdir(parents=True)
    existing.write_text("existing content", encoding="utf-8")
    report = diagnostic.report(_RUN_ID)
    assert report["text_capture"] == {"status": "write_failed"}
    assert content not in repr(report) and existing.read_text(encoding="utf-8") == "existing content"
