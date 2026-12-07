"""Configuration for the provider smoke command."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal, cast

from dotenv import dotenv_values

from marketplace_agent.application.interfaces.llm import ProviderError, ProviderErrorCode


@dataclass(frozen=True, slots=True)
class Settings:
    provider: Literal["fake", "gemini"]
    model: str | None
    api_key: str | None = field(repr=False)
    timeout_seconds: float = 20.0
    max_output_tokens: int = 1024


def load_settings(
    env_path: Path = Path(".env"), environ: Mapping[str, str] | None = None
) -> Settings:
    try:
        values = dotenv_values(env_path, interpolate=False)
        values.update(os.environ if environ is None else environ)
        timeout = float(values.get("LLM_TIMEOUT_SECONDS") or "20")
        max_tokens = int(values.get("LLM_MAX_OUTPUT_TOKENS") or "1024")
    except (OSError, ValueError):
        pass
    else:
        provider = (values.get("LLM_PROVIDER") or "fake").strip().lower()
        if (
            provider in {"fake", "gemini"}
            and isfinite(timeout) and 0 < timeout <= 60
            and 1 <= max_tokens <= 4096
        ):
            return Settings(
                provider=cast(Literal["fake", "gemini"], provider),
                model=(values.get("LLM_MODEL") or "").strip() or None,
                api_key=(values.get("GEMINI_API_KEY") or "").strip() or None,
                timeout_seconds=timeout,
                max_output_tokens=max_tokens,
            )
    raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION)
