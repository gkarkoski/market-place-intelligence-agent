"""Compose scoped marketplace reads and separate local investigation history."""

import argparse
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from json import dumps
from pathlib import Path
from time import perf_counter

from marketplace_agent.application.agent.contracts import (
    DEDICATED_SYNTHESIS_SCHEMA, INTEGER_BUDGET_LIMITS, MAX_INVESTIGATION_SECONDS, PRELIMINARY_ANALYSIS_SCHEMA, TIME_BUDGET_FIELDS,
    InvalidInvestigationBudget, InvestigationBudget, InvestigationRequest, StopReason, with_follow_up_request, with_review_request,
)
from marketplace_agent.application.agent.service import MAX_COLLECTION_ROUNDS, InvestigationService
from marketplace_agent.application.interfaces.investigation_store import InvestigationStorageError
from marketplace_agent.application.interfaces.llm import LlmProvider, ProviderError, ProviderErrorCode, ProviderStage
from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.application.marketplace_queries import default_window
from marketplace_agent.config import (
    APPROVED_OLLAMA_MODELS, DEFAULT_OLLAMA_CONTEXT_TOKENS, DEFAULT_OLLAMA_TEMPERATURE, GEMINI_MAX_OUTPUT_TOKENS,
    MAX_OLLAMA_CONTEXT_TOKENS, MIN_OLLAMA_CONTEXT_TOKENS, PREFERRED_OLLAMA_MODEL, load_gemini_api_key, load_ollama_url,
    ollama_context_error, valid_ollama_temperature,
)
from marketplace_agent.diagnostics.ollama_limit import OllamaLimitDiagnostics
from marketplace_agent.domain.metrics import (
    DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS, MetricsWindow, utc_midnight,
)
from marketplace_agent.infrastructure.persistence.investigation_reads import SQLiteInvestigationReader
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore, investigation_history_path
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace, dataset_fingerprint
from marketplace_agent.infrastructure.persistence.sqlite import connect
from marketplace_agent.infrastructure.synthetic.marketplace import SYNTHETIC_BASELINE_FINGERPRINT
from marketplace_agent.investigation_demo import make_demo_provider
from marketplace_agent.marketplace_cli import _DEFAULT_DB, _emit, _parse_cutoff

_APPROVED_GEMINI_MODELS = {"gemini-3.1-flash-lite"}


def _numeric_option(name: str, converter: Callable[[str], int | float]) -> Callable[[str], int | float]:
    def parse(value: str) -> int | float:
        try:
            return converter(value)
        except (ValueError, OverflowError):
            raise argparse.ArgumentTypeError(f"invalid_configuration: {name} requires a numeric value.") from None
    return parse


def add_ollama_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ollama-url", help="Loopback URL for Ollama. Defaults to OLLAMA_BASE_URL.")
    parser.add_argument("--ollama-context-tokens", type=_numeric_option("ollama_context_tokens", int),
                        default=DEFAULT_OLLAMA_CONTEXT_TOKENS,
                        help=f"Ollama context window in tokens [{MIN_OLLAMA_CONTEXT_TOKENS}, {MAX_OLLAMA_CONTEXT_TOKENS}]. "
                             "Default %(default)s. Must exceed the output budget.")
    parser.add_argument("--ollama-think", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--ollama-temperature", type=_numeric_option("ollama_temperature", float),
                        help=f"Nonnegative Ollama sampling temperature. Defaults to {DEFAULT_OLLAMA_TEMPERATURE:g}.")


def add_investigation_command(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("investigate", help="Investigate one listing with scoped read tools.",
                                  allow_abbrev=False)
    parser.add_argument("--listing-id", required=True)
    parser.add_argument("--db", type=Path, default=_DEFAULT_DB,
                        help="Read-only dataset. Results are saved beside it in <db>.investigations.sqlite3.")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--as-of", type=_parse_cutoff)
    parser.add_argument("--response-hours", type=int, default=DEFAULT_RESPONSE_HOURS)
    parser.add_argument("--min-comparables", type=int, default=DEFAULT_MIN_COMPARABLES)
    parser.add_argument("--provider", choices=("fake", "gemini", "ollama"), default="fake")
    parser.add_argument("--model", help=f"Explicit live model. Preferred Ollama tag: {PREFERRED_OLLAMA_MODEL}.")
    parser.add_argument("--live", action="store_true", help="Permit requests to the explicitly selected model.")
    parser.add_argument("--fake-scenario", choices=("healthy", "price"), default="healthy")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--collection-rounds", type=int, choices=range(1, MAX_COLLECTION_ROUNDS + 1),
                        help="Enable separate Ollama synthesis and cap autonomous collection rounds.")
    parser.add_argument("--ollama-limit-diagnostics", action="store_true",
                        help="Report metadata and text signals for a limited Ollama reply.")
    parser.add_argument("--ollama-capture-limited-text", action="store_true",
                        help="Save a bounded assistant excerpt for the verified synthetic snapshot. Requires limit diagnostics.")
    add_ollama_options(parser)
    defaults = InvestigationBudget()
    units = {"max_output_tokens": "Output tokens per generation", "result_bytes": "Bytes per tool result",
             "context_bytes": "Cumulative application context in bytes"}
    for name, (low, high) in INTEGER_BUDGET_LIMITS.items():
        label = units.get(name, name.replace("_", " ").capitalize())
        provider_note = f". Gemini cap {GEMINI_MAX_OUTPUT_TOKENS}" if name == "max_output_tokens" else ""
        parser.add_argument(f"--{name.replace('_', '-')}", type=_numeric_option(name, int), default=getattr(defaults, name),
                            help=f"{label} [{low}, {high}]. Default %(default)s{provider_note}.")
    for name in TIME_BUDGET_FIELDS:
        parser.add_argument(f"--{name.replace('_', '-')}", type=_numeric_option(name, float), default=getattr(defaults, name),
                            help=f"{name.replace('_', ' ').capitalize()} (0, {MAX_INVESTIGATION_SECONDS}]. Default %(default)s.")


def _make_live_provider(model: str) -> LlmProvider:
    api_key = load_gemini_api_key()
    if not api_key:
        raise ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="missing_credentials")
    try:
        from marketplace_agent.infrastructure.llm.gemini import GeminiProvider
    except ModuleNotFoundError as error:
        if error.name not in {"google", "google.genai", "httpx2"}:
            raise
        raise ProviderError(ProviderErrorCode.UNSUPPORTED_CAPABILITY, category="missing_dependency") from None
    return GeminiProvider(model, api_key)


def _factory(args: argparse.Namespace, diagnostics: OllamaLimitDiagnostics | None) -> Callable[[], LlmProvider]:
    if args.provider == "fake" and not args.live and args.model is None:
        return lambda: make_demo_provider(args.fake_scenario)
    if args.provider == "gemini" and args.live and args.model in _APPROVED_GEMINI_MODELS:
        return lambda: _make_live_provider(args.model)
    if args.provider == "ollama" and args.live and args.model in APPROVED_OLLAMA_MODELS:
        schema = DEDICATED_SYNTHESIS_SCHEMA if args.collection_rounds is not None else PRELIMINARY_ANALYSIS_SCHEMA
        return lambda: OllamaProvider(
            args.model, base_url=load_ollama_url(args.ollama_url), context_tokens=args.ollama_context_tokens,
            think=args.ollama_think, temperature=args.ollama_temperature,
            final_schema=with_follow_up_request(with_review_request(schema)),
            on_limited_response=diagnostics.observe if diagnostics else None,
        )
    raise ValueError("Live investigation requires --live, an explicit --provider and an approved --model.")


def _reject_configuration(args: argparse.Namespace, detail: str | None = None) -> int:
    print("Investigation rejected (invalid_configuration). See investigate --help.", file=sys.stderr)
    if detail is not None:
        print(f"invalid_configuration: {detail}", file=sys.stderr)
    if args.trace:
        diagnostic = ProviderError(ProviderErrorCode.INVALID_CONFIGURATION, category="invalid_configuration")
        print(dumps({
            "provider": args.provider, "model": args.model if args.model in (_APPROVED_GEMINI_MODELS | APPROVED_OLLAMA_MODELS) else None,
            "trace": [{"stage": "provider", "outcome": "error",
                       "provider_diagnostic": asdict(diagnostic.diagnostic(ProviderStage.CONFIGURATION))}],
        }), file=sys.stderr)
    return 2


def run_investigation(args: argparse.Namespace) -> int:
    diagnostics = None
    try:
        if args.ollama_temperature is None:
            args.ollama_temperature = DEFAULT_OLLAMA_TEMPERATURE
        elif args.provider != "ollama" or not valid_ollama_temperature(args.ollama_temperature):
            raise InvalidInvestigationBudget("ollama_temperature requires Ollama and a finite nonnegative value.")
        budget = InvestigationBudget(
            args.llm_calls, args.tool_calls, args.deadline_seconds, args.timeout_seconds,
            args.max_output_tokens, args.result_bytes, args.context_bytes,
        )
        if args.provider == "ollama":
            if error := ollama_context_error(args.ollama_context_tokens, budget.max_output_tokens):
                raise InvalidInvestigationBudget(error)
        elif args.provider == "gemini" and budget.max_output_tokens > GEMINI_MAX_OUTPUT_TOKENS:
            raise InvalidInvestigationBudget(f"max_output_tokens={budget.max_output_tokens} exceeds the Gemini "
                                             f"investigation limit of {GEMINI_MAX_OUTPUT_TOKENS}.")
        if args.ollama_capture_limited_text and not args.ollama_limit_diagnostics:
            raise InvalidInvestigationBudget("--ollama-capture-limited-text requires --ollama-limit-diagnostics.")
        if args.ollama_limit_diagnostics:
            if args.provider != "ollama" or not args.live:
                raise InvalidInvestigationBudget("Ollama limit diagnostics require --provider ollama --live.")
            diagnostics = OllamaLimitDiagnostics(capture_text=args.ollama_capture_limited_text)
        if args.collection_rounds is not None and (args.provider != "ollama" or not args.live):
            raise InvalidInvestigationBudget("--collection-rounds requires --provider ollama --live.")
        factory = _factory(args, diagnostics)
        if (args.start is None) != (args.end is None):
            raise ValueError("Specify both dates for an explicit window.")
        window = None
        if args.end is not None:
            window = MetricsWindow(args.start, args.end, args.as_of or utc_midnight(args.end))
        elif args.as_of is not None:
            standard = default_window(args.as_of.date())
            window = MetricsWindow(standard.start, standard.end, args.as_of)
        request = InvestigationRequest(args.listing_id, window, args.response_hours, args.min_comparables, budget=budget)
    except InvalidInvestigationBudget as error:
        return _reject_configuration(args, str(error))
    except (ValueError, OverflowError):
        return _reject_configuration(args)

    started = perf_counter()
    expires = started + budget.deadline_seconds
    try:
        with connect(args.db, timeout=min(0.25, budget.deadline_seconds)) as connection:
            connection.execute("PRAGMA query_only = ON")
            connection.set_progress_handler(lambda: int(perf_counter() >= expires), 1000)
            reader = SQLiteInvestigationReader(connection)
            if args.ollama_capture_limited_text:
                receipt = SQLiteMarketplace(connection).dataset_receipt()
                if (receipt.fingerprint != SYNTHETIC_BASELINE_FINGERPRINT
                        or dataset_fingerprint(connection, receipt.identity) != SYNTHETIC_BASELINE_FINGERPRINT):
                    return _reject_configuration(args, "Text capture requires the verified original synthetic snapshot.")
            history = SQLiteInvestigationStore(investigation_history_path(args.db))
            service = InvestigationService(reader, factory, provider=args.provider, model=args.model,
                                           collection_rounds=args.collection_rounds, store=history)
            result = service.investigate(request)
    except InvestigationStorageError:
        print("Investigation failed (history_unavailable). Could not confirm durable storage.", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, DatasetConflict):
        print("Investigation failed (database_unavailable). A readable, compatible database is required.", file=sys.stderr)
        return 1
    payload = asdict(result)
    if result.interpretation is None:
        del payload["interpretation"]
    if result.decision_validation is None:
        del payload["decision_validation"]
    if result.review_request is None:
        del payload["review_request"]
    if result.follow_up_request is None:
        del payload["follow_up_request"]
    if diagnostics is not None:
        payload["ollama_limit_diagnostics"] = diagnostics.report(result.run_id)
    if args.provider == "ollama":
        payload["provider_settings"] = {
            "context_tokens_requested": args.ollama_context_tokens, "think": args.ollama_think,
            "temperature": args.ollama_temperature,
            "timeout_seconds": args.timeout_seconds, "max_output_tokens": args.max_output_tokens,
        }
    if args.trace:
        payload["trace"] = [{key: value for key, value in event.items() if value is not None}
                            for event in payload["trace"]]
    else:
        del payload["trace"]
    _emit(payload)
    if result.stop_reason is StopReason.COMPLETED:
        return 0
    if result.stop_reason in (StopReason.INVALID_REQUEST, StopReason.LISTING_UNAVAILABLE):
        return 2
    return 1
