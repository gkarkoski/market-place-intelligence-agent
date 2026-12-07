"""Command-line entry point for the Marketplace Intelligence Agent."""

import argparse
import sqlite3
import sys
from collections.abc import Sequence

from marketplace_agent.application.interfaces.llm import ProviderError, ProviderErrorCode
from marketplace_agent.marketplace_cli import add_marketplace_commands
from marketplace_agent.provider_smoke import run_provider_smoke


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
    smoke.add_argument("--live", action="store_true", help="Allow requests to Gemini.")
    add_marketplace_commands(subparsers)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if hasattr(args, "marketplace_handler"):
        try:
            args.marketplace_handler(args)
        except (OSError, ValueError, sqlite3.Error, OverflowError) as error:
            print(f"Marketplace command failed: {error}", file=sys.stderr)
            return 1
        return 0

    try:
        provider = run_provider_smoke(live=args.live)
    except ModuleNotFoundError as error:
        if not args.live or error.name not in {"google", "google.genai", "httpx2"}:
            raise
        print("Provider smoke failed. Install the 'gemini' extra.", file=sys.stderr)
        return 1
    except ProviderError as error:
        print(f"Provider smoke failed ({error.code.value}).", file=sys.stderr)
        if error.code is ProviderErrorCode.INVALID_CONFIGURATION:
            print("Use fake without --live, or configure Gemini with --live. See README.md.", file=sys.stderr)
        if error.retry_after_seconds is not None:
            print(f"Retry after {error.retry_after_seconds:g} seconds.", file=sys.stderr)
        return 1
    print(f"Provider smoke passed ({provider}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
