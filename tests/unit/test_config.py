from pathlib import Path

import pytest

from marketplace_agent.application.interfaces.llm import ProviderError
from marketplace_agent.config import APPROVED_OLLAMA_MODELS, PREFERRED_OLLAMA_MODEL, load_settings


def test_local_preference_preserves_explicit_non_experimental_choices() -> None:
    assert PREFERRED_OLLAMA_MODEL == "qwen3:8b"
    assert APPROVED_OLLAMA_MODELS == {"qwen3:8b", "qwen2.5:7b", "qwen3:4b"}


def test_environment_overrides_dotenv_without_exposing_the_key(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\nLLM_MAX_OUTPUT_TOKENS=25\nGEMINI_API_KEY=fixture-secret\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file, {"LLM_MODEL": "fixture-model", "LLM_MAX_OUTPUT_TOKENS": "99"})
    assert settings.provider == "gemini"
    assert settings.model == "fixture-model"
    assert settings.max_output_tokens == 99
    assert settings.api_key == "fixture-secret"
    assert "fixture-secret" not in repr(settings)


@pytest.mark.parametrize("environ", [
    {"LLM_PROVIDER": "other"},
    {"LLM_MAX_OUTPUT_TOKENS": "0"},
    {"LLM_MAX_OUTPUT_TOKENS": "4097"},
    {"LLM_TIMEOUT_SECONDS": "NaN"},
    {"LLM_TIMEOUT_SECONDS": "61"},
    {"LLM_TIMEOUT_SECONDS": "fixture-secret"},
])
def test_invalid_configuration_returns_a_safe_error(tmp_path: Path, environ: dict[str, str]) -> None:
    with pytest.raises(ProviderError, match="^invalid_configuration$") as failure:
        load_settings(tmp_path / ".env", environ)
    assert failure.value.__context__ is None
