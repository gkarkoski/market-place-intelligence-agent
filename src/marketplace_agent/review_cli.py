"""Local operator commands for investigation review requests."""

import argparse
import sqlite3
import sys
from pathlib import Path

from marketplace_agent.application.interfaces.investigation_store import InvestigationConflict, InvestigationStorageError
from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.domain.human_review import ReviewDisposition, ReviewResolution
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore, investigation_history_path
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace
from marketplace_agent.infrastructure.persistence.sqlite import connect
from marketplace_agent.marketplace_cli import _DEFAULT_DB, _emit


def add_review_command(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("review", help="Inspect and resolve local human review requests.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="review_command", required=True)
    list_reviews = commands.add_parser("list", help="List requests for a listing.", allow_abbrev=False)
    show = commands.add_parser("show", help="Show a request and its source investigation.", allow_abbrev=False)
    resolve = commands.add_parser("resolve", help="Record a human disposition.", allow_abbrev=False)
    for command in (list_reviews, show, resolve):
        command.add_argument("--db", type=Path, default=_DEFAULT_DB, help="Read-only marketplace dataset.")
        command.add_argument("--listing-id", required=True)
    for command in (show, resolve):
        command.add_argument("--run-id", required=True)
    resolve.add_argument("--disposition", required=True, type=ReviewDisposition, choices=tuple(ReviewDisposition))
    resolve.add_argument("--reviewer", required=True, help="Operator name for the local audit record.")
    resolve.add_argument("--note", required=True, help="Reason for the manual disposition.")


def run_review(args: argparse.Namespace) -> int:
    try:
        resolution = (ReviewResolution(args.disposition, args.reviewer, args.note)
                      if args.review_command == "resolve" else None)
    except ValueError:
        print("Invalid reviewer or disposition note.", file=sys.stderr)
        return 2

    try:
        with connect(args.db) as connection:
            fingerprint = SQLiteMarketplace(connection).dataset_receipt().fingerprint
        store = SQLiteInvestigationStore(investigation_history_path(args.db))
        if args.review_command == "list":
            _emit(store.list_reviews(fingerprint, args.listing_id))
            return 0
        if resolution is not None:
            review = store.resolve_review(fingerprint, args.listing_id, args.run_id, resolution)
            payload = review
        else:
            review = store.get_review(fingerprint, args.listing_id, args.run_id)
            payload = {
                "review": review,
                "investigation": store.get(fingerprint, args.listing_id, args.run_id),
            } if review is not None else None
        if review is None:
            print("Review request not found for this listing and dataset.", file=sys.stderr)
            return 2
        _emit(payload)
        return 0
    except InvestigationConflict:
        print("Review already has a different resolution.", file=sys.stderr)
        return 1
    except (InvestigationStorageError, DatasetConflict, OSError, sqlite3.Error):
        print("Review storage unavailable.", file=sys.stderr)
        return 1
