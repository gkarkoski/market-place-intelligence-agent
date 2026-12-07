"""SQLite implementation of marketplace read and seed ports."""

import sqlite3
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from json import dumps
from typing import cast

from marketplace_agent.application.interfaces.marketplace import DatasetConflict, SeedReceipt
from marketplace_agent.domain.marketplace import (
    LISTING_COUNT, Condition, Conversation, Dataset, DatasetIdentity, Listing, MetricDay,
)
from marketplace_agent.domain.metrics import ComparablePrice, ConversationObservation, MetricsWindow, utc_midnight
from marketplace_agent.infrastructure.persistence.integrity import temporal_violations
from marketplace_agent.infrastructure.persistence.sqlite import require_current_schema, write_transaction

_TABLE_KEYS = {
    "categories": "id", "product_families": "id", "sellers": "id", "listings": "id",
    "listing_metric_days": "listing_id, day_utc", "conversations": "id", "messages": "id",
}


def _epoch(value: datetime) -> int:
    if value.utcoffset() != timedelta(0) or value.microsecond:
        raise ValueError("Stored timestamps must use UTC and whole seconds.")
    return int(value.timestamp())


def _utc(value: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=value)


def _listing(row: sqlite3.Row) -> Listing:
    return Listing(
        row["id"], row["seller_id"], row["category_id"], row["product_family_id"], row["region"],
        cast(Condition, row["condition"]), row["title"], row["description"], row["price_cents"],
        row["photo_count"], _utc(row["published_at"]),
    )


def dataset_fingerprint(connection: sqlite3.Connection, identity: DatasetIdentity) -> str:
    digest = sha256()

    def add(value: object) -> None:
        digest.update(dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")

    add((identity.seed, identity.generator_version, identity.reference_date.isoformat()))
    for table, keys in _TABLE_KEYS.items():
        add(table)
        for row in connection.execute(f"SELECT * FROM {table} ORDER BY {keys}"):
            add(tuple(row))
    return digest.hexdigest()


class SQLiteMarketplace:
    def __init__(self, connection: sqlite3.Connection) -> None:
        require_current_schema(connection)
        self._connection = connection

    def _stored_receipt(self) -> SeedReceipt | None:
        row = self._connection.execute("SELECT * FROM seed_metadata WHERE id = 1").fetchone()
        if row is None:
            return None
        identity = DatasetIdentity(row["seed"], row["generator_version"], date.fromisoformat(row["reference_date"]))
        return SeedReceipt(identity, row["fingerprint"], created=False)

    def dataset_receipt(self) -> SeedReceipt:
        receipt = self._stored_receipt()
        if receipt is None:
            raise DatasetConflict("No dataset has been seeded.")
        return receipt

    def seed(self, dataset: Dataset) -> SeedReceipt:
        with write_transaction(self._connection):
            existing = self._stored_receipt()
            if existing is not None:
                if existing.identity != dataset.identity:
                    raise DatasetConflict("This database contains a different dataset. Use a new database file.")
                if dataset_fingerprint(self._connection, existing.identity) != existing.fingerprint:
                    raise DatasetConflict("Stored rows differ from the dataset fingerprint.")
                return existing
            if any(self._connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in _TABLE_KEYS):
                raise DatasetConflict("This database has rows without seed metadata. Use a new database file.")
            if len(dataset.listings) != LISTING_COUNT:
                raise ValueError(f"The dataset must contain exactly {LISTING_COUNT} listings.")
            self._insert_dataset(dataset)
            violations = temporal_violations(self._connection, dataset.identity.reference_date)
            failed = [name for name, count in violations.items() if count]
            if failed:
                raise DatasetConflict("Dataset integrity checks failed: " + ", ".join(failed) + ".")
            fingerprint = dataset_fingerprint(self._connection, dataset.identity)
            identity = dataset.identity
            self._connection.execute(
                """INSERT INTO seed_metadata (id, seed, generator_version, reference_date, listing_count, fingerprint)
                   VALUES (1, ?, ?, ?, ?, ?)""",
                (identity.seed, identity.generator_version, identity.reference_date.isoformat(),
                 LISTING_COUNT, fingerprint),
            )
            return SeedReceipt(identity, fingerprint, created=True)

    def _insert_dataset(self, dataset: Dataset) -> None:
        insert = self._connection.executemany
        insert("INSERT INTO categories (id, name) VALUES (?, ?)",
               ((entry.id, entry.name) for entry in dataset.categories))
        insert("INSERT INTO product_families (id, category_id, name) VALUES (?, ?, ?)",
               ((entry.id, entry.category_id, entry.name) for entry in dataset.product_families))
        insert("INSERT INTO sellers (id, created_at) VALUES (?, ?)",
               ((entry.id, _epoch(entry.created_at)) for entry in dataset.sellers))
        insert("""INSERT INTO listings (id, seller_id, category_id, product_family_id, region, condition,
                     title, description, price_cents, photo_count, published_at)
                  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
               ((entry.id, entry.seller_id, entry.category_id, entry.product_family_id, entry.region,
                 entry.condition, entry.title, entry.description, entry.price_cents,
                 entry.photo_count, _epoch(entry.published_at)) for entry in dataset.listings))
        insert("INSERT INTO listing_metric_days (listing_id, day_utc, views, observed_sales) VALUES (?, ?, ?, ?)",
               ((entry.listing_id, entry.day.isoformat(), entry.views, entry.observed_sales)
                for entry in dataset.metric_days))
        insert("INSERT INTO conversations (id, listing_id, buyer_key, started_at) VALUES (?, ?, ?, ?)",
               ((entry.id, entry.listing_id, entry.buyer_key, _epoch(entry.started_at))
                for entry in dataset.conversations))
        insert("INSERT INTO messages (id, conversation_id, sender_role, sent_at, body) VALUES (?, ?, ?, ?, ?)",
               ((entry.id, entry.conversation_id, entry.sender, _epoch(entry.sent_at), entry.body)
                for entry in dataset.messages))

    def get_listing(self, listing_id: str) -> Listing | None:
        row = self._connection.execute("SELECT * FROM listings WHERE id = ?", (listing_id,)).fetchone()
        return _listing(row) if row else None

    def list_listings(self, limit: int) -> tuple[Listing, ...]:
        if not 1 <= limit <= LISTING_COUNT:
            raise ValueError(f"Listing limit must be between 1 and {LISTING_COUNT}.")
        return tuple(_listing(row) for row in self._connection.execute(
            "SELECT * FROM listings ORDER BY id LIMIT ?", (limit,),
        ))

    def metric_days(self, listing_id: str, window: MetricsWindow) -> tuple[MetricDay, ...]:
        rows = self._connection.execute(
            """SELECT day_utc, views, observed_sales FROM listing_metric_days
               WHERE listing_id = ? AND day_utc >= ? AND day_utc < ? ORDER BY day_utc""",
            (listing_id, window.start.isoformat(), window.end.isoformat()),
        )
        return tuple(MetricDay(listing_id, date.fromisoformat(day), views, sales) for day, views, sales in rows)

    def conversations(self, listing_id: str, window: MetricsWindow) -> tuple[ConversationObservation, ...]:
        rows = self._connection.execute(
            """SELECT c.id, c.buyer_key, c.started_at, (
                 SELECT min(m.sent_at) FROM messages m WHERE m.conversation_id = c.id
                    AND m.sender_role = 'seller' AND m.sent_at < ?
               ) AS first_reply FROM conversations c
               WHERE c.listing_id = ? AND c.started_at >= ? AND c.started_at < ?
               ORDER BY c.started_at, c.id""",
            (window.as_of.timestamp(), listing_id, _epoch(utc_midnight(window.start)),
             _epoch(utc_midnight(window.end))),
        )
        return tuple(ConversationObservation(
            Conversation(row["id"], listing_id, row["buyer_key"], _utc(row["started_at"])),
            _utc(row["first_reply"]) if row["first_reply"] is not None else None,
        ) for row in rows)

    def comparable_prices(self, listing: Listing, as_of: datetime) -> tuple[ComparablePrice, ...]:
        if as_of.utcoffset() != timedelta(0):
            raise ValueError("The comparison cutoff must be in UTC.")
        return tuple(ComparablePrice(price, seller_id) for price, seller_id in self._connection.execute(
            """SELECT price_cents, seller_id FROM listings WHERE product_family_id = ? AND category_id = ?
                 AND condition = ? AND region = ? AND published_at < ? AND id <> ?
               ORDER BY price_cents, id""",
            (listing.product_family_id, listing.category_id, listing.condition, listing.region,
             as_of.timestamp(), listing.id),
        ))
