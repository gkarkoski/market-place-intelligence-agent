"""Checks for cross-table invariants the SQLite schema cannot express directly."""

import sqlite3
from datetime import date, timedelta

from marketplace_agent.domain.marketplace import HISTORY_DAYS
from marketplace_agent.domain.metrics import utc_midnight


def temporal_violations(connection: sqlite3.Connection, reference_date: date) -> dict[str, int]:
    start = reference_date - timedelta(days=HISTORY_DAYS)
    cutoff = int(utc_midnight(reference_date).timestamp())
    queries = {
        "listings_before_seller_creation": (
            """SELECT count(*) FROM listings l JOIN sellers s ON s.id = l.seller_id
               WHERE l.published_at < s.created_at""", (),
        ),
        "listings_outside_history": (
            "SELECT count(*) FROM listings WHERE published_at < ? OR published_at >= ?",
            (int(utc_midnight(start).timestamp()), cutoff),
        ),
        "daily_rows_outside_listing_history": (
            """SELECT count(*) FROM listing_metric_days d JOIN listings l ON l.id = d.listing_id
               WHERE CAST(strftime('%s', d.day_utc) AS INTEGER) < l.published_at OR d.day_utc >= ?""",
            (reference_date.isoformat(),),
        ),
        "conversations_outside_listing_history": (
            """SELECT count(*) FROM conversations c JOIN listings l ON l.id = c.listing_id
               WHERE c.started_at < l.published_at OR c.started_at >= ?""", (cutoff,),
        ),
        "messages_outside_conversation_history": (
            """SELECT count(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id
               WHERE m.sent_at < c.started_at OR m.sent_at >= ?
                  OR (m.sender_role = 'seller' AND m.sent_at = c.started_at)""", (cutoff,),
        ),
        "conversations_without_initial_buyer_message": (
            """SELECT count(*) FROM conversations c WHERE NOT EXISTS (
                 SELECT 1 FROM messages m WHERE m.conversation_id = c.id
                   AND m.sender_role = 'buyer' AND m.sent_at = c.started_at)""", (),
        ),
        "days_with_more_conversations_than_views": (
            """WITH contacts AS (
                 SELECT listing_id, date(started_at, 'unixepoch') AS day, count(*) AS total
                 FROM conversations GROUP BY listing_id, day
               ) SELECT count(*) FROM contacts c JOIN listing_metric_days d
                 ON d.listing_id = c.listing_id AND d.day_utc = c.day WHERE c.total > d.views""", (),
        ),
        "days_with_sales_without_same_day_responses": (
            """WITH first_replies AS (
                 SELECT c.listing_id, date(c.started_at, 'unixepoch') AS day,
                        date(min(m.sent_at), 'unixepoch') AS first_reply_day
                 FROM conversations c JOIN messages m ON m.conversation_id = c.id
                 WHERE m.sender_role = 'seller' GROUP BY c.id
               ), answered AS (
                 SELECT listing_id, day, count(*) AS total FROM first_replies
                 WHERE first_reply_day = day GROUP BY listing_id, day
               ) SELECT count(*) FROM listing_metric_days d LEFT JOIN answered a
                 ON d.listing_id = a.listing_id AND d.day_utc = a.day
               WHERE d.observed_sales > coalesce(a.total, 0)""", (),
        ),
    }
    return {name: connection.execute(sql, params).fetchone()[0] for name, (sql, params) in queries.items()}
