"""Read-only operator command for scheduled follow-ups."""

import argparse
import sqlite3
import sys
from pathlib import Path

from marketplace_agent.application.interfaces.investigation_store import InvestigationStorageError
from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore, investigation_history_path
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace
from marketplace_agent.infrastructure.persistence.sqlite import connect
from marketplace_agent.marketplace_cli import _DEFAULT_DB, _emit


def add_follow_up_command(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("follow-up", help="Inspect scheduled follow-ups.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="follow_up_command", required=True)
    list_follow_ups = commands.add_parser("list", help="List follow-up records for a listing.", allow_abbrev=False)
    list_follow_ups.add_argument("--db", type=Path, default=_DEFAULT_DB, help="Read-only marketplace dataset.")
    list_follow_ups.add_argument("--listing-id", required=True)


def run_follow_up(args: argparse.Namespace) -> int:
    try:
        with connect(args.db) as connection:
            fingerprint = SQLiteMarketplace(connection).dataset_receipt().fingerprint
        store = SQLiteInvestigationStore(investigation_history_path(args.db))
        _emit(store.list_follow_ups(fingerprint, args.listing_id))
    except (InvestigationStorageError, DatasetConflict, OSError, sqlite3.Error):
        print("Follow-up storage unavailable.", file=sys.stderr)
        return 1
    return 0
