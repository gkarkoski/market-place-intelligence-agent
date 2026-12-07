"""Local composition and CLI handlers for the synthetic marketplace."""

import argparse
from dataclasses import asdict
from datetime import date, datetime, timedelta
from json import dumps
from pathlib import Path

from marketplace_agent.application.marketplace_queries import (
    default_window, metrics_payload, price_benchmark_payload, read_listing_snapshot,
)
from marketplace_agent.application.seed_marketplace import seed_marketplace
from marketplace_agent.domain.metrics import (
    DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS, MetricsWindow, utc_midnight,
)
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace
from marketplace_agent.infrastructure.persistence.sqlite import connect, migrate
from marketplace_agent.infrastructure.synthetic.ground_truth import read_ground_truth, write_ground_truth
from marketplace_agent.infrastructure.synthetic.marketplace import (
    DEFAULT_REFERENCE_DATE, DEFAULT_SEED, generate_marketplace,
)
from marketplace_agent.infrastructure.synthetic.quality import audit_dataset

_DEFAULT_DB = Path("data/marketplace.sqlite3")
_DEFAULT_LABELS = Path("data/evaluation/ground-truth.json")


def _parse_cutoff(value: str) -> datetime:
    try:
        if len(value) == 10:
            return utc_midnight(date.fromisoformat(value))
        parsed = datetime.fromisoformat(value)
        if parsed.utcoffset() == timedelta(0):
            return parsed
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a UTC date or ISO timestamp ending in Z, for example 2026-12-01T12:00:00Z.")


def _emit(payload: object, output: Path | None = None) -> None:
    text = dumps(payload, indent=2, ensure_ascii=False, default=str)
    if output is None:
        print(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        print(f"Dataset quality report saved to {output}.")


def _seed(args: argparse.Namespace) -> None:
    if args.db.resolve() == args.ground_truth.resolve():
        raise ValueError("Use separate paths for the runtime database and evaluation file.")
    bundle = generate_marketplace(args.seed, args.reference_date)
    with connect(args.db, writable=True) as connection:
        migrate(connection)
        repository = SQLiteMarketplace(connection)
        result = seed_marketplace(bundle, repository, repository,
                                  lambda payload: write_ground_truth(args.ground_truth, payload))
    _emit({"status": "created" if result.created else "reused", "listings": len(bundle.dataset.listings),
           "database": args.db, "ground_truth": args.ground_truth, "fingerprint": result.fingerprint,
           "reference_date": result.identity.reference_date})


def _read(args: argparse.Namespace) -> None:
    with connect(args.db) as connection:
        repository = SQLiteMarketplace(connection)
        if args.command == "listings":
            _emit([asdict(listing) for listing in repository.list_listings(args.limit)])
        elif args.command == "listing":
            listing = repository.get_listing(args.listing_id)
            if listing is None:
                raise ValueError("Listing was not found.")
            _emit(asdict(listing))
        else:
            reference = repository.dataset_receipt().identity.reference_date
            if (args.start is None) != (args.end is None):
                raise ValueError("Provide both --start and --end, or omit both.")
            cutoff = args.as_of or utc_midnight(args.end or reference)
            standard = default_window(cutoff.date())
            window = MetricsWindow(args.start or standard.start, args.end or standard.end, cutoff)
            snapshot = read_listing_snapshot(repository, args.listing_id, window,
                                             response_hours=args.response_hours, minimum_sample=args.min_comparables)
            _emit({"listing": asdict(snapshot.listing), "metrics": metrics_payload(snapshot.metrics),
                   "price_benchmark": price_benchmark_payload(snapshot.price_benchmark),
                   "window": {**asdict(window), "as_of": window.as_of.isoformat()},
                   "response_sla_hours": args.response_hours, "min_comparable_sample": args.min_comparables})


def _audit(args: argparse.Namespace) -> None:
    if args.output is not None and args.output.resolve() in {args.db.resolve(), args.ground_truth.resolve()}:
        raise ValueError("The report output must differ from the database and evaluation file.")
    with connect(args.db) as connection:
        report = audit_dataset(connection, read_ground_truth(args.ground_truth))
    _emit(report, args.output)


def add_marketplace_commands(subparsers: argparse._SubParsersAction) -> None:
    commands = {
        "seed": ("Create or reuse the synthetic marketplace database.", _seed),
        "listings": ("List sample listings with their IDs.", _read),
        "listing": ("Read one listing.", _read),
        "metrics": ("Read windowed listing metrics and a price benchmark.", _read),
        "dataset-quality": ("Audit a persisted synthetic dataset and its evaluation labels.", _audit),
    }
    parsers = {}
    for name, (help_text, handler) in commands.items():
        parser = subparsers.add_parser(name, help=help_text, allow_abbrev=False)
        parser.set_defaults(marketplace_handler=handler)
        parser.add_argument("--db", type=Path, default=_DEFAULT_DB)
        parsers[name] = parser
    parsers["seed"].add_argument("--seed", type=int, default=DEFAULT_SEED)
    parsers["seed"].add_argument("--reference-date", type=date.fromisoformat, default=DEFAULT_REFERENCE_DATE)
    for name in ("seed", "dataset-quality"):
        parsers[name].add_argument("--ground-truth", type=Path, default=_DEFAULT_LABELS)
    parsers["listings"].add_argument("--limit", type=int, default=10)
    for name in ("listing", "metrics"):
        parsers[name].add_argument("--listing-id", required=True)
    metrics = parsers["metrics"]
    metrics.add_argument("--start", type=date.fromisoformat, help="First included UTC day.")
    metrics.add_argument("--end", type=date.fromisoformat, help="First excluded UTC day.")
    metrics.add_argument("--as-of", type=_parse_cutoff,
                         help="UTC analysis cutoff. Defaults to --end at UTC midnight, or the dataset snapshot.")
    metrics.add_argument("--response-hours", type=int, default=DEFAULT_RESPONSE_HOURS)
    metrics.add_argument("--min-comparables", type=int, default=DEFAULT_MIN_COMPARABLES)
    parsers["dataset-quality"].add_argument("--output", type=Path)
