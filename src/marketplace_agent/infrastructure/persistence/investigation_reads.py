"""Read-only SQL projections for the investigation tool boundary."""

import sqlite3
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

from marketplace_agent.application.interfaces.investigation_reads import (
    Cohort, CohortMetrics, ConversationExcerpt, ConversationPosition, InvestigationReadError, MessageExcerpt,
)
from marketplace_agent.application.interfaces.marketplace import DatasetConflict, SeedReceipt
from marketplace_agent.domain.marketplace import Listing
from marketplace_agent.domain.metrics import MetricsWindow, ResponseMetrics, utc_midnight
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace, _utc

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _read(operation: Callable[_P, _T]) -> Callable[_P, _T]:
    @wraps(operation)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return operation(*args, **kwargs)
        except sqlite3.Error as error:
            raise InvestigationReadError(
                interrupted=getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT,
            ) from None
    return run


_COHORT_FILTERS: dict[Cohort, str] = {
    "seller": "seller_id = :seller",
    "category": "category_id = :category AND id <> :subject",
    "segment": """category_id = :category AND id <> :subject
                  AND product_family_id = :family AND condition = :condition AND region = :region""",
}

# Each input to per_listing has at most one row per listing.
_COHORT_SQL = """
WITH population AS (
    SELECT id, max(:start_day, CASE WHEN time(published_at, 'unixepoch') = '00:00:00'
        THEN date(published_at, 'unixepoch') ELSE date(published_at, 'unixepoch', '+1 day')
        END) AS first_day
    FROM listings WHERE ({predicate}) AND published_at < :end_at
), views AS (
    SELECT p.id, count(*) AS covered_days, sum(d.views) AS observed_views
    FROM population p JOIN listing_metric_days d
      ON d.listing_id = p.id AND d.day_utc >= p.first_day AND d.day_utc < :end_day
    GROUP BY p.id
), contact_buyers AS (
    SELECT p.id, count(DISTINCT c.buyer_key) AS buyers
    FROM population p JOIN conversations c
      ON c.listing_id = p.id AND c.started_at >= unixepoch(p.first_day) AND c.started_at < :end_at
    GROUP BY p.id
), openings AS (
    SELECT c.listing_id, c.started_at + :sla_seconds AS due_at, (
        SELECT min(m.sent_at) FROM messages m
        WHERE m.conversation_id = c.id AND m.sender_role = 'seller' AND m.sent_at < :cutoff
    ) AS replied_at
    FROM population p JOIN conversations c ON c.listing_id = p.id
    WHERE c.started_at >= :start_at AND c.started_at < :end_at
), replies AS (
    SELECT listing_id, count(*) FILTER (WHERE due_at < :cutoff) AS eligible,
           count(*) FILTER (WHERE due_at >= :cutoff) AS pending,
           count(*) FILTER (WHERE due_at < :cutoff AND replied_at <= due_at) AS on_time,
           count(*) FILTER (WHERE due_at < :cutoff AND replied_at > due_at) AS late,
           count(*) FILTER (WHERE due_at < :cutoff AND replied_at IS NULL) AS no_reply
    FROM openings GROUP BY listing_id
), per_listing AS (
    SELECT p.id, max(0, unixepoch(:end_day) - unixepoch(p.first_day)) / 86400 AS expected_days,
           v.covered_days, v.observed_views, coalesce(b.buyers, 0) AS buyers,
           r.eligible, r.pending, r.on_time, r.late, r.no_reply
    FROM population p LEFT JOIN views v ON p.id = v.id
    LEFT JOIN contact_buyers b ON p.id = b.id LEFT JOIN replies r ON p.id = r.listing_id
), eligible_contacts AS (
    SELECT *, covered_days = expected_days AND observed_views > 0 AS contact_defined
    FROM per_listing
)
SELECT count(*) AS listing_count, count(*) FILTER (WHERE id = :subject) AS subject_included,
       coalesce(sum(expected_days), 0) AS expected_days, coalesce(sum(covered_days), 0) AS covered_days,
       sum(observed_views) AS observed_views, count(*) FILTER (WHERE contact_defined) AS rate_count,
       coalesce(sum(observed_views) FILTER (WHERE contact_defined), 0) AS rate_views,
       coalesce(sum(buyers) FILTER (WHERE contact_defined), 0) AS rate_buyers,
       count(*) FILTER (WHERE eligible > 0) AS listings_with_eligible,
       count(*) FILTER (WHERE late + no_reply > 0) AS listings_with_breach,
       coalesce(sum(eligible), 0) AS eligible, coalesce(sum(on_time), 0) AS on_time,
       coalesce(sum(late), 0) AS late, coalesce(sum(no_reply), 0) AS no_reply,
       coalesce(sum(pending), 0) AS pending
FROM eligible_contacts
"""


class SQLiteInvestigationReader(SQLiteMarketplace):
    """Use a mode=ro connection configured by the composition root."""

    get_listing = _read(SQLiteMarketplace.get_listing)
    metric_days = _read(SQLiteMarketplace.metric_days)
    conversations = _read(SQLiteMarketplace.conversations)
    comparable_prices = _read(SQLiteMarketplace.comparable_prices)

    @_read
    def dataset_receipt(self) -> SeedReceipt:
        try:
            return super().dataset_receipt()
        except ValueError:
            raise DatasetConflict("Invalid or missing dataset metadata.") from None

    @_read
    def cohort_metrics(
        self, listing: Listing, window: MetricsWindow, response_hours: int, cohort: Cohort,
    ) -> CohortMetrics:
        row = self._connection.execute(_COHORT_SQL.format(predicate=_COHORT_FILTERS[cohort]), {
            "subject": listing.id, "seller": listing.seller_id, "category": listing.category_id,
            "family": listing.product_family_id, "condition": listing.condition, "region": listing.region,
            "start_day": window.start.isoformat(), "end_day": window.end.isoformat(),
            "start_at": utc_midnight(window.start).timestamp(), "end_at": utc_midnight(window.end).timestamp(),
            "cutoff": window.as_of.timestamp(), "sla_seconds": response_hours * 3600,
        }).fetchone()
        return CohortMetrics(
            row["listing_count"], bool(row["subject_included"]), row["expected_days"],
            row["covered_days"], row["observed_views"], row["rate_count"], row["rate_views"],
            row["rate_buyers"], row["listings_with_eligible"], row["listings_with_breach"],
            ResponseMetrics(row["eligible"], row["on_time"], row["late"], row["no_reply"], row["pending"]),
        )

    @_read
    def conversation_page(
        self, listing_id: str, window: MetricsWindow, after: ConversationPosition | None, count: int,
    ) -> tuple[ConversationExcerpt, ...]:
        rows = self._connection.execute(
            """SELECT id, started_at FROM conversations
               WHERE listing_id = :listing AND started_at >= :start AND started_at < :end
                 AND (:after_time IS NULL OR (started_at, id) > (:after_time, :after_id))
               ORDER BY started_at, id LIMIT :count""",
            {"listing": listing_id, "start": utc_midnight(window.start).timestamp(),
             "end": utc_midnight(window.end).timestamp(), "after_time": after.started_at.timestamp() if after else None,
             "after_id": after.id if after else None, "count": count},
        ).fetchall()
        return tuple(self._excerpt(row, window) for row in rows)

    def _excerpt(self, row: sqlite3.Row, window: MetricsWindow) -> ConversationExcerpt:
        messages = self._connection.execute(
            """SELECT sender_role, sent_at, substr(body, 1, 240) AS body, length(body) > 240 AS truncated
               FROM messages WHERE conversation_id = ? AND sent_at < ?
               ORDER BY sent_at, id LIMIT 5""",
            (row["id"], window.as_of.timestamp()),
        ).fetchall()
        return ConversationExcerpt(
            ConversationPosition(_utc(row["started_at"]), row["id"]),
            tuple(MessageExcerpt(role, _utc(sent_at), body, bool(truncated))
                  for role, sent_at, body, truncated in messages[:4]),
            len(messages) > 4,
        )
