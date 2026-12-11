"""Configuration for the provider and investigation commands."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from re import fullmatch
from typing import Literal, cast

from dotenv import dotenv_values

from marketplace_agent.application.interfaces.llm import ProviderError, ProviderErrorCode, ProviderStage

PREFERRED_OLLAMA_MODEL = "qwen3:8b"
APPROVED_OLLAMA_MODELS = frozenset({"qwen2.5:7b", "qwen3:4b", PREFERRED_OLLAMA_MODEL})
DEFAULT_OLLAMA_CONTEXT_TOKENS = 8192
DEFAULT_OLLAMA_TEMPERATURE = 0.0
MIN_OLLAMA_CONTEXT_TOKENS = 256
MAX_OLLAMA_CONTEXT_TOKENS = 131072
GEMINI_MAX_OUTPUT_TOKENS = 4096


@dataclass(frozen=True, slots=True)
class Settings:
    provider: Literal["fake", "gemini"]
    model: str | None
    api_key: str | None = field(repr=False)
    timeout_seconds: float = 20.0
    max_output_tokens: int = 1024


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    provider: str | None
    model: str | None
    provider_source: str
    model_source: str
    context_tokens: int | None = None
    think: str | None = None
    timeout_seconds: float | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None


def valid_ollama_temperature(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < float("inf")


def ollama_context_error(context_tokens: int, output_tokens: int) -> str | None:
    bounds = f"[{MIN_OLLAMA_CONTEXT_TOKENS}, {MAX_OLLAMA_CONTEXT_TOKENS}]"
    if type(context_tokens) is not int:
        return f"ollama_context_tokens must be an integer in {bounds}."
    if not MIN_OLLAMA_CONTEXT_TOKENS <= context_tokens <= MAX_OLLAMA_CONTEXT_TOKENS:
        return f"ollama_context_tokens={context_tokens} is outside {bounds}."
    if output_tokens >= context_tokens:
        return (f"max_output_tokens={output_tokens} must be less than ollama_context_tokens={context_tokens} "
                "to leave room for input.")
    return None


def _configuration_error() -> ProviderError:
    return ProviderError(
        ProviderErrorCode.INVALID_CONFIGURATION, stage=ProviderStage.CONFIGURATION, category="invalid_configuration",
    )


def load_ollama_url(
    explicit_url: str | None, env_path: Path = Path(".env"), environ: Mapping[str, str] | None = None,
) -> str:
    if explicit_url is not None:
        return explicit_url
    process = os.environ if environ is None else environ
    if "OLLAMA_BASE_URL" in process:
        return process["OLLAMA_BASE_URL"]
    try:
        value = dotenv_values(env_path, interpolate=False).get("OLLAMA_BASE_URL")
    except OSError:
        raise _configuration_error() from None
    return "http://localhost:11434" if value is None else value


def load_gemini_api_key(env_path: Path = Path(".env"), environ: Mapping[str, str] | None = None) -> str | None:
    process = os.environ if environ is None else environ
    if "GEMINI_API_KEY" in process:
        return process["GEMINI_API_KEY"].strip() or None
    try:
        value = dotenv_values(env_path, interpolate=False).get("GEMINI_API_KEY")
    except OSError:
        raise _configuration_error() from None
    return (value or "").strip() or None


def load_settings(
    env_path: Path = Path(".env"), environ: Mapping[str, str] | None = None, *,
    on_resolved: Callable[[ProviderSelection], None] | None = None,
) -> Settings:
    process = os.environ if environ is None else environ
    try:
        file_values = dotenv_values(env_path, interpolate=False)
    except OSError:
        raise _configuration_error() from None
    values = {**file_values, **process}
    provider = (values.get("LLM_PROVIDER") or "fake").strip().lower()
    model = (values.get("LLM_MODEL") or "").strip() or None
    api_key = (values.get("GEMINI_API_KEY") or "").strip() or None
    if on_resolved is not None:
        def source(key: str) -> str:
            return "process_environment" if key in process else "dotenv" if key in file_values else "default"

        safe_model = model if provider == "gemini" and model and model != api_key and fullmatch(
            r"(?:models/)?(?:gemini|gemma)-[A-Za-z0-9][A-Za-z0-9._-]{0,80}", model,
        ) else None
        on_resolved(ProviderSelection(
            provider if provider in {"fake", "gemini"} and provider != api_key else None,
            safe_model, source("LLM_PROVIDER") if values.get("LLM_PROVIDER") else "default", source("LLM_MODEL"),
        ))
    try:
        timeout = float(values.get("LLM_TIMEOUT_SECONDS") or "20")
        max_tokens = int(values.get("LLM_MAX_OUTPUT_TOKENS") or "1024")
    except ValueError:
        pass
    else:
        if (
            provider in {"fake", "gemini"}
            and isfinite(timeout) and 0 < timeout <= 60
            and 1 <= max_tokens <= GEMINI_MAX_OUTPUT_TOKENS
        ):
            return Settings(
                provider=cast(Literal["fake", "gemini"], provider),
                model=model,
                api_key=api_key,
                timeout_seconds=timeout,
                max_output_tokens=max_tokens,
            )
    raise _configuration_error()
