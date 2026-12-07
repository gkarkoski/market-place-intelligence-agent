"""Command-line entry point for the Marketplace Intelligence Agent."""

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Display help for the project's command-line interface."""
    parser = argparse.ArgumentParser(
        prog="marketplace-agent",
        description="Investigate conversion bottlenecks in a synthetic marketplace.",
    )
    parser.parse_args(argv)
    parser.print_help()
    return 0
