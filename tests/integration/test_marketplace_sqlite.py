import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.domain.metrics import ComparablePrice, MetricsWindow, calculate_price_benchmark
from marketplace_agent.infrastructure.persistence import sqlite
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace


def test_migrations_enable_foreign_keys_and_are_idempotent(tmp_path: Path) -> None:
    with sqlite.connect(tmp_path / "marketplace.sqlite3", writable=True) as connection:
        sqlite.migrate(connection)
        sqlite.migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO product_families VALUES ('f', 'missing', 'Família')")
        connection.execute("PRAGMA user_version = 99")
        with pytest.raises(DatasetConflict, match="Unsupported SQLite schema version"):
            sqlite.migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 99


def test_migration_failure_rolls_back_schema_and_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite, "MIGRATIONS", (("CREATE TABLE first (id INTEGER)", "invalid SQL"),))
    with sqlite.connect(tmp_path / "broken.sqlite3", writable=True) as connection:
        with pytest.raises(sqlite3.OperationalError):
            sqlite.migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 0
        assert connection.execute("SELECT name FROM sqlite_schema").fetchall() == []


def test_unversioned_database_with_unrelated_rows_is_preserved(tmp_path: Path) -> None:
    with sqlite.connect(tmp_path / "unrelated.sqlite3", writable=True) as connection:
        connection.execute("CREATE TABLE unrelated (id INTEGER)")
        connection.execute("INSERT INTO unrelated VALUES (42)")
        with pytest.raises(DatasetConflict, match="not empty"):
            sqlite.migrate(connection)
        assert connection.execute("SELECT id FROM unrelated").fetchone()[0] == 42


def test_comparables_require_family_segment_time_and_exclude_source(tmp_path: Path) -> None:
    cutoff = datetime(2026, 11, 15, tzinfo=UTC)
    before, after = int(cutoff.timestamp()) - 60, int(cutoff.timestamp()) + 60
    with sqlite.connect(tmp_path / "comparables.sqlite3", writable=True) as connection:
        sqlite.migrate(connection)
        connection.executemany("INSERT INTO categories VALUES (?, ?)", (("home", "Casa"), ("tools", "Ferramentas")))
        connection.execute("INSERT INTO sellers VALUES ('s', ?)", (before - 60,))
        connection.executemany("INSERT INTO product_families VALUES (?, 'home', ?)",
                               (("chair", "Cadeira"), ("table", "Mesa")))
        early = int((cutoff - timedelta(days=4)).timestamp())
        connection.execute("UPDATE sellers SET created_at = ? WHERE id = 's'", (early - 60,))
        rows = (("subject", "chair", "SP", "used", 500, early), ("peer", "chair", "SP", "used", 1000, before),
                ("future", "chair", "SP", "used", 100, after), ("at-cutoff", "chair", "SP", "used", 100, int(cutoff.timestamp())),
                ("new", "chair", "SP", "new", 1, before), ("region", "chair", "PE", "used", 2, before),
                ("different-model", "table", "SP", "used", 3, before))
        sql = """INSERT INTO listings VALUES (?, 's', 'home', ?, ?, ?, 'Produto', NULL, ?, 2, ?)"""
        connection.executemany(sql, rows)
        repository = SQLiteMarketplace(connection)
        listing = repository.get_listing("subject")
        assert listing is not None and repository.comparable_prices(listing, cutoff) == (ComparablePrice(1000, "s"),)
        assert repository.get_listing("' OR 1 = 1 --") is None
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE listings SET category_id = 'tools' WHERE id = 'subject'")

        started = int((cutoff - timedelta(days=2, hours=1)).timestamp())
        connection.execute("INSERT INTO conversations VALUES ('c', 'subject', 'b', ?)", (started,))
        connection.execute("INSERT INTO messages VALUES ('future', 'c', 'seller', ?, 'Oi!')", (after,))
        window = MetricsWindow(date(2026, 11, 1), cutoff.date(), cutoff)
        assert repository.conversations("subject", window)[0].first_seller_reply_at is None

        connection.execute(sql, ("same-seller", "chair", "SP", "used", 1500, before))
        connection.execute("INSERT INTO sellers VALUES ('s2', ?)", (early - 60,))
        connection.execute(sql, ("other-seller", "chair", "SP", "used", 2000, before))
        connection.execute("UPDATE listings SET seller_id = 's2' WHERE id = 'other-seller'")
        benchmark = calculate_price_benchmark(listing, repository.comparable_prices(listing, cutoff), 3, cutoff)
        assert (benchmark.sample_size, benchmark.distinct_seller_count, benchmark.median_price_cents) == (3, 2, 1500)


def test_schema_rejects_invalid_values_and_duplicate_daily_metrics(tmp_path: Path) -> None:
    with sqlite.connect(tmp_path / "constraints.sqlite3", writable=True) as connection:
        sqlite.migrate(connection)
        connection.execute("INSERT INTO categories VALUES ('home', 'Casa')")
        connection.execute("INSERT INTO product_families VALUES ('chair', 'home', 'Cadeira')")
        connection.execute("INSERT INTO sellers VALUES ('s', 0)")
        connection.execute("INSERT INTO listings VALUES ('l', 's', 'home', 'chair', 'SP', 'used', 'Cadeira', NULL, 12000, 1, 0)")
        connection.execute("INSERT INTO conversations VALUES ('c', 'l', 'b', 0)")
        connection.execute("INSERT INTO listing_metric_days VALUES ('l', '2026-11-01', 0, 0)")
        for statement in (
            "UPDATE listings SET price_cents = -1 WHERE id = 'l'",
            "UPDATE listing_metric_days SET views = -1 WHERE listing_id = 'l'",
            "INSERT INTO messages VALUES ('m', 'c', 'invalid-role', 0, 'Texto')",
            "INSERT INTO listing_metric_days VALUES ('l', '2026-11-01', 1, 0)",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(statement)
        assert connection.execute("SELECT price_cents FROM listings").fetchone()[0] == 12000
        assert connection.execute("SELECT views FROM listing_metric_days").fetchone()[0] == 0
