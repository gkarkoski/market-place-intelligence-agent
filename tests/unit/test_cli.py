import builtins
import sys
from json import loads
from pathlib import Path

import pytest

from marketplace_agent.main import main


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--help"])

    captured = capsys.readouterr()
    assert result.value.code == 0
    assert "usage: marketplace-agent" in captured.out
    assert "--help" in captured.out
    assert captured.err == ""


def test_provider_smoke_works_when_gemini_import_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setitem(sys.modules, "marketplace_agent.infrastructure.llm.gemini", None)
    assert main(["provider-smoke"]) == 0
    assert capsys.readouterr().out == "Provider smoke passed (fake).\n"


@pytest.mark.parametrize(("provider", "arguments"), [
    ("gemini", ["provider-smoke"]),
    ("fake", ["provider-smoke", "--live"]),
])
def test_live_provider_requires_explicit_matching_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    provider: str, arguments: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("LLM_MODEL", "fixture-model")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-secret")
    assert main(arguments) == 1
    error = capsys.readouterr().err
    assert "invalid_configuration" in error
    assert "fixture-secret" not in error


def test_live_provider_reports_missing_optional_sdk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "fixture-model")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-secret")
    original_import = builtins.__import__

    def import_without_sdk(name, *args, **kwargs):
        if name == "marketplace_agent.infrastructure.llm.gemini":
            raise ModuleNotFoundError(name="google.genai")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_sdk)
    assert main(["provider-smoke", "--live"]) == 1
    error = capsys.readouterr().err
    assert "Install the 'gemini' extra" in error
    assert "fixture-secret" not in error


def test_smoke_resolves_dotenv_values_before_reporting_configuration_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for key in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    Path(".env").write_text("LLM_PROVIDER=gemini\nLLM_MODEL=gemini-2.5-flash\nGEMINI_API_KEY=fixture-secret\n",
                            encoding="utf-8")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "invalid")
    assert main(["provider-smoke", "--live"]) == 1
    captured = capsys.readouterr()
    report = loads(captured.err.splitlines()[-1])
    assert report["provider"] == "gemini" and report["model"] == "gemini-2.5-flash"
    assert report["provider_source"] == report["model_source"] == "dotenv"
    assert report["diagnostic"]["stage"] == "configuration"
    assert "fixture-secret" not in captured.err + captured.out


@pytest.mark.parametrize("value", ["gemini-a-key-in-the-model-field", "https://example.invalid/?key=secret"])
def test_smoke_never_prints_pasted_credential_or_url_as_resolved_model(tmp_path, monkeypatch, capsys, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", value)
    monkeypatch.setenv("GEMINI_API_KEY", value)
    assert main(["provider-smoke"]) == 1
    report = capsys.readouterr().err
    assert loads(report.splitlines()[-1])["model"] is None
    assert value not in report
