"""SQLite connection and transaction management."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.infrastructure.persistence.migrations import MIGRATIONS


@contextmanager
def connect(
    path: Path, *, writable: bool = False, timeout: float = 5.0,
) -> Iterator[sqlite3.Connection]:
    if writable:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "rwc" if writable else "ro"
    with closing(sqlite3.connect(path.resolve().as_uri() + f"?mode={mode}", uri=True,
                                 isolation_level=None, timeout=timeout)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise RuntimeError("SQLite foreign key checks are unavailable.")
        yield connection


@contextmanager
def write_transaction(connection: sqlite3.Connection) -> Iterator[None]:
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        yield


def migrate(connection: sqlite3.Connection) -> None:
    with write_transaction(connection):
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if not 0 <= version <= len(MIGRATIONS):
            raise DatasetConflict(f"Unsupported SQLite schema version: {version}.")
        if version == 0 and connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' LIMIT 1"
        ).fetchone():
            raise DatasetConflict("The unversioned database is not empty.")
        for number, statements in enumerate(MIGRATIONS[version:], start=version + 1):
            for statement in statements:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {number}")
    connection.execute("PRAGMA journal_mode = WAL").fetchone()


def require_current_schema(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version != len(MIGRATIONS):
        raise DatasetConflict("Expected a current marketplace schema. Run seed on a marketplace database.")
