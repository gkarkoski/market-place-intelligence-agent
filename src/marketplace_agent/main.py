"""Command-line entry point for the Marketplace Intelligence Agent."""

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from json import dumps

from marketplace_agent.application.agent.contracts import MAX_INVESTIGATION_OUTPUT_TOKENS, MAX_INVESTIGATION_SECONDS
from marketplace_agent.application.interfaces.llm import CapabilityCheck, ProviderError, ProviderErrorCode, ProviderStage
from marketplace_agent.config import (
    DEFAULT_OLLAMA_CONTEXT_TOKENS, DEFAULT_OLLAMA_TEMPERATURE, PREFERRED_OLLAMA_MODEL, ProviderSelection,
)
from marketplace_agent.follow_up_cli import add_follow_up_command, run_follow_up
from marketplace_agent.investigation_cli import _numeric_option, add_investigation_command, add_ollama_options, run_investigation
from marketplace_agent.marketplace_cli import add_marketplace_commands
from marketplace_agent.provider_smoke import run_ollama_smoke, run_provider_smoke
from marketplace_agent.review_cli import add_review_command, run_review


def _provider_smoke(args: argparse.Namespace) -> int:
    selection = ProviderSelection(None, None, "unresolved", "unresolved")
    capability = None

    def resolve(value: ProviderSelection) -> None:
        nonlocal selection
        selection = value

    def checked(value: CapabilityCheck) -> None:
        nonlocal capability
        capability = value

    def selection_fields() -> dict:
        fields = asdict(selection)
        if selection.temperature is None:
            del fields["temperature"]
        return fields

    try:
        if args.provider == "ollama":
            provider = run_ollama_smoke(
                live=args.live, model=args.model, base_url=args.ollama_url,
                context_tokens=args.ollama_context_tokens, think=args.ollama_think,
                temperature=DEFAULT_OLLAMA_TEMPERATURE if args.ollama_temperature is None else args.ollama_temperature,
                timeout_seconds=20.0 if args.timeout_seconds is None else args.timeout_seconds,
                max_output_tokens=1024 if args.max_output_tokens is None else args.max_output_tokens,
                on_resolved=resolve, on_capability=checked,
            )
        elif (args.model is not None or args.ollama_url is not None or args.ollama_think != "auto"
              or args.ollama_context_tokens != DEFAULT_OLLAMA_CONTEXT_TOKENS or args.timeout_seconds is not None
              or args.max_output_tokens is not None or args.ollama_temperature is not None):
            raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="ollama_selection_required")
        else:
            provider = run_provider_smoke(live=args.live, on_resolved=resolve, on_capability=checked)
    except ModuleNotFoundError as error:
        if not args.live or error.name not in {"google", "google.genai", "httpx2"}:
            raise
        failure = ProviderError(ProviderErrorCode.UNSUPPORTED_CAPABILITY, category="missing_dependency")
        message = "Provider smoke failed. Install the 'gemini' extra."
    except ProviderError as error:
        failure = error
        message = f"Provider smoke failed ({error.code.value})."
    else:
        print(dumps({**selection_fields(), "status": "passed", "capability": asdict(capability) if capability else None}),
              file=sys.stderr)
        print(f"Provider smoke passed ({provider}).")
        return 0

    diagnostic = failure.diagnostic(ProviderStage.CONFIGURATION, capability=capability)
    print(message, file=sys.stderr)
    print(dumps({**selection_fields(), "status": "failed", "diagnostic": asdict(diagnostic)}), file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(
        prog="marketplace-agent",
        description="Investigate conversion bottlenecks in a synthetic marketplace.",
    )
    subparsers = parser.add_subparsers(dest="command")
    smoke = subparsers.add_parser(
        "provider-smoke", help="Run the two-turn LLM provider smoke test.", allow_abbrev=False,
    )
    smoke.add_argument("--live", action="store_true", help="Allow requests to the selected live provider.")
    smoke.add_argument("--provider", choices=("ollama",), help="Explicitly select Ollama. Gemini uses local settings.")
    smoke.add_argument("--model", help=f"Explicit Ollama model tag. Preferred: {PREFERRED_OLLAMA_MODEL}.")
    smoke.add_argument("--timeout-seconds", type=_numeric_option("timeout_seconds", float),
                       help=f"Ollama timeout in seconds (0, {MAX_INVESTIGATION_SECONDS}]. Default 20.")
    smoke.add_argument("--max-output-tokens", type=_numeric_option("max_output_tokens", int),
                       help=f"Ollama output tokens per generation [1, {MAX_INVESTIGATION_OUTPUT_TOKENS}]. Default 1024.")
    add_ollama_options(smoke)
    add_marketplace_commands(subparsers)
    add_investigation_command(subparsers)
    add_review_command(subparsers)
    add_follow_up_command(subparsers)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "investigate":
        return run_investigation(args)
    if args.command == "review":
        return run_review(args)
    if args.command == "follow-up":
        return run_follow_up(args)

    if hasattr(args, "marketplace_handler"):
        try:
            args.marketplace_handler(args)
        except (OSError, ValueError, sqlite3.Error, OverflowError) as error:
            print(f"Marketplace command failed: {error}", file=sys.stderr)
            return 1
        return 0

    return _provider_smoke(args)


if __name__ == "__main__":
    raise SystemExit(main())
