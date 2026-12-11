"""Append-only, listing-scoped history in a separate SQLite database."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from hashlib import sha256
from json import dumps, loads
from pathlib import Path

from marketplace_agent.application.interfaces.investigation_store import (
    InvestigationConflict, InvestigationRecord, InvestigationStorageError,
)
from marketplace_agent.application.interfaces.llm import JsonObject
from marketplace_agent.domain.follow_up import FollowUpRequest
from marketplace_agent.domain.human_review import ReviewResolution
from marketplace_agent.infrastructure.persistence.sqlite import connect, write_transaction

_APPLICATION_ID = 0x4D494148  # MIAH
_MIGRATIONS = ((
    """CREATE TABLE executions (
        sequence INTEGER PRIMARY KEY,
        run_id TEXT NOT NULL UNIQUE,
        record_digest TEXT NOT NULL,
        dataset_fingerprint TEXT NOT NULL CHECK (length(dataset_fingerprint) = 64),
        listing_id TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        response_hours INTEGER NOT NULL CHECK (response_hours > 0),
        minimum_sample INTEGER NOT NULL CHECK (minimum_sample > 0),
        provider TEXT NOT NULL,
        model TEXT,
        stop_reason TEXT NOT NULL,
        elapsed_ms REAL NOT NULL CHECK (elapsed_ms >= 0),
        evidence_status TEXT NOT NULL,
        counters TEXT NOT NULL CHECK (json_valid(counters)),
        usage TEXT NOT NULL CHECK (json_valid(usage)),
        error_code TEXT,
        retryable INTEGER CHECK (retryable IN (0, 1)),
        retry_after_seconds REAL CHECK (retry_after_seconds >= 0)
    )""",
    "CREATE INDEX listing_history ON executions(dataset_fingerprint, listing_id, sequence DESC)",
    """CREATE TABLE investigation_evidence (
        run_id TEXT NOT NULL REFERENCES executions(run_id),
        position INTEGER NOT NULL CHECK (position >= 0),
        call_id TEXT NOT NULL,
        tool TEXT NOT NULL,
        original_call_id TEXT NOT NULL,
        excerpt TEXT CHECK (excerpt IS NULL OR json_valid(excerpt)),
        PRIMARY KEY (run_id, call_id),
        UNIQUE (run_id, position),
        FOREIGN KEY (run_id, original_call_id) REFERENCES investigation_evidence(run_id, call_id),
        CHECK ((call_id = original_call_id) = (excerpt IS NOT NULL))
    )""",
    """CREATE TABLE investigations (
        run_id TEXT NOT NULL PRIMARY KEY REFERENCES executions(run_id),
        facts TEXT NOT NULL CHECK (json_valid(facts)),
        analysis TEXT CHECK (analysis IS NULL OR json_valid(analysis)),
        interpretation TEXT CHECK (interpretation IS NULL OR json_valid(interpretation)),
        decision_validation TEXT CHECK (decision_validation IS NULL OR json_valid(decision_validation)),
        CHECK ((analysis IS NULL) = (decision_validation IS NULL)),
        CHECK (interpretation IS NULL OR analysis IS NOT NULL)
    )""",
), (
    """CREATE TABLE human_reviews (
        run_id TEXT NOT NULL PRIMARY KEY REFERENCES investigations(run_id),
        reason TEXT NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 300),
        evidence_call_ids TEXT NOT NULL CHECK (json_valid(evidence_call_ids) AND json_type(evidence_call_ids) = 'array'),
        requested_at TEXT NOT NULL,
        disposition TEXT CHECK (disposition IN ('approved', 'rejected')),
        reviewer TEXT CHECK (length(trim(reviewer)) BETWEEN 1 AND 80),
        note TEXT CHECK (length(trim(note)) BETWEEN 1 AND 500),
        resolved_at TEXT,
        CHECK ((disposition IS NULL) = (reviewer IS NULL)
               AND (disposition IS NULL) = (note IS NULL)
               AND (disposition IS NULL) = (resolved_at IS NULL))
    )""",
), (
    """CREATE TABLE follow_up_tasks (
        run_id TEXT NOT NULL PRIMARY KEY REFERENCES investigations(run_id),
        idempotency_key TEXT NOT NULL,
        reason TEXT NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 300),
        evidence_call_ids TEXT NOT NULL CHECK (json_valid(evidence_call_ids) AND json_type(evidence_call_ids) = 'array'),
        due_at TEXT NOT NULL,
        requested_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('pending', 'duplicate')),
        duplicate_of_run_id TEXT,
        UNIQUE (run_id, idempotency_key),
        FOREIGN KEY (duplicate_of_run_id, idempotency_key) REFERENCES follow_up_tasks(run_id, idempotency_key),
        CHECK ((status = 'duplicate') = (duplicate_of_run_id IS NOT NULL)),
        CHECK (run_id <> duplicate_of_run_id)
    )""",
    """CREATE UNIQUE INDEX follow_up_unique_task ON follow_up_tasks(idempotency_key)
       WHERE duplicate_of_run_id IS NULL""",
))

_REVIEW_SELECT = """SELECT h.*, e.dataset_fingerprint, e.listing_id, e.stop_reason,
                           COALESCE(h.disposition, 'pending') AS status
                    FROM executions e JOIN human_reviews h USING (run_id)
                    WHERE e.dataset_fingerprint = ? AND e.listing_id = ?"""


def investigation_history_path(dataset: Path) -> Path:
    return dataset.with_name(dataset.name + ".investigations.sqlite3")


def _schema(connection: sqlite3.Connection, *, writable: bool) -> None:
    app_id = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if writable and app_id == version == 0:
        if connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            raise InvestigationStorageError("Unrecognized history database.")
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    elif app_id != _APPLICATION_ID or not 1 <= version <= len(_MIGRATIONS):
        raise InvestigationStorageError("Incompatible history database.")
    if not writable:
        return
    for number, statements in enumerate(_MIGRATIONS[version:], start=version + 1):
        for statement in statements:
            connection.execute(statement)
        connection.execute(f"PRAGMA user_version = {number}")


def _json(value: object) -> str:
    return dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _optional_json(value: object) -> str | None:
    return None if value is None else _json(value)


def _action_row(row: sqlite3.Row) -> JsonObject:
    result = dict(row)
    result["evidence_call_ids"] = loads(result["evidence_call_ids"])
    return result


def _insert_follow_up(
    connection: sqlite3.Connection, record: InvestigationRecord, proposal: FollowUpRequest, recorded_at: str,
) -> None:
    result = record.result
    window = result.facts.get("window")
    cutoff = window.get("as_of") if isinstance(window, dict) else None
    if (not isinstance(cutoff, str)
            or date.fromisoformat(proposal.due_date) <= max(datetime.fromisoformat(recorded_at).date(),
                                                          datetime.fromisoformat(cutoff).date())):
        raise InvestigationStorageError("Follow-up date must be after the current UTC date and source cutoff.")
    due_at = f"{proposal.due_date}T00:00:00+00:00"
    key = sha256(_json((record.dataset_fingerprint, result.listing_id, due_at)).encode("utf-8")).hexdigest()
    existing = connection.execute(
        "SELECT run_id FROM follow_up_tasks WHERE idempotency_key = ? AND duplicate_of_run_id IS NULL", (key,),
    ).fetchone()
    duplicate_of = existing["run_id"] if existing is not None else None
    connection.execute(
        """INSERT INTO follow_up_tasks (
               run_id, idempotency_key, reason, evidence_call_ids, due_at, requested_at, status, duplicate_of_run_id
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (result.run_id, key, proposal.reason, _json(proposal.evidence_call_ids), due_at, recorded_at,
         "pending" if duplicate_of is None else "duplicate", duplicate_of),
    )


def _load(connection: sqlite3.Connection, fingerprint: str, listing_id: str, run_id: str) -> JsonObject | None:
    row = connection.execute(
        """SELECT e.*, i.facts, i.analysis, i.interpretation, i.decision_validation
           FROM executions e JOIN investigations i USING (run_id)
           WHERE dataset_fingerprint = ? AND listing_id = ? AND run_id = ?""",
        (fingerprint, listing_id, run_id),
    ).fetchone()
    if row is None:
        return None
    result = dict(row)
    del result["sequence"]
    del result["record_digest"]
    if result["retryable"] is not None:
        result["retryable"] = bool(result["retryable"])
    for key in ("usage", "counters", "facts", "analysis", "interpretation", "decision_validation"):
        if result[key] is not None:
            result[key] = loads(result[key])
    evidence = connection.execute(
        """SELECT call_id, tool, original_call_id, excerpt FROM investigation_evidence
           WHERE run_id = ? ORDER BY position""", (run_id,),
    )
    result["evidence"] = [
        {**item, "excerpt": loads(item["excerpt"]) if item["excerpt"] is not None else None}
        for item in evidence
    ]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version >= 2:
        review = connection.execute(
            "SELECT reason, evidence_call_ids FROM human_reviews WHERE run_id = ?", (run_id,),
        ).fetchone()
        if review is not None:
            result["review_request"] = _action_row(review)
    if version >= 3:
        follow_up = connection.execute(
            "SELECT reason, evidence_call_ids, substr(due_at, 1, 10) AS due_date FROM follow_up_tasks WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if follow_up is not None:
            result["follow_up_request"] = _action_row(follow_up)
    return result


class SQLiteInvestigationStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    @contextmanager
    def _open(self, *, writable: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with connect(self._path, writable=writable) as connection:
                if writable:
                    with write_transaction(connection):
                        _schema(connection, writable=True)
                    connection.execute("PRAGMA journal_mode = WAL").fetchone()
                else:
                    _schema(connection, writable=False)
                yield connection
        except (OSError, sqlite3.Error, ValueError) as error:
            raise InvestigationStorageError("Investigation history unavailable.") from error

    def save(self, record: InvestigationRecord) -> bool:
        result = record.result
        # Trace events and provider-specific diagnostic captures are transient.
        data = asdict(replace(result, trace=()))
        del data["trace"]
        review = result.review_request
        if review is None:
            del data["review_request"]  # Keep pre-review record digests valid on replay.
        elif (result.analysis is None
              or result.stop_reason not in ("completed", "insufficient_evidence")
              or not set(review.evidence_call_ids).issubset(result.analysis.evidence_call_ids)
              or not set(review.evidence_call_ids).issubset(ref.call_id for ref in result.evidence)):
            raise InvestigationStorageError("Invalid review proposal for this investigation.")
        follow_up = result.follow_up_request
        if follow_up is None:
            del data["follow_up_request"]  # Preserve replay idempotency for records created before schema v3.
        elif (result.analysis is None
              or result.stop_reason not in ("completed", "insufficient_evidence")
              or not set(follow_up.evidence_call_ids).issubset(result.analysis.evidence_call_ids)
              or not set(follow_up.evidence_call_ids).issubset(ref.call_id for ref in result.evidence)):
            raise InvestigationStorageError("Invalid follow-up proposal for this investigation.")
        data.update(dataset_fingerprint=record.dataset_fingerprint, response_hours=record.response_hours,
                    minimum_sample=record.minimum_sample)
        digest = sha256(_json(data).encode("utf-8")).hexdigest()
        with self._open(writable=True) as connection, write_transaction(connection):
            previous = connection.execute(
                "SELECT record_digest FROM executions WHERE run_id = ?", (result.run_id,),
            ).fetchone()
            if previous is not None:
                if previous["record_digest"] != digest:
                    raise InvestigationConflict("Conflicting investigation run ID.")
                return False
            recorded_at = datetime.now(UTC).isoformat()
            connection.execute(
                """INSERT INTO executions (
                       run_id, record_digest, dataset_fingerprint, listing_id, recorded_at, response_hours, minimum_sample,
                       provider, model, stop_reason, elapsed_ms, evidence_status, counters, usage,
                       error_code, retryable, retry_after_seconds
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (result.run_id, digest, record.dataset_fingerprint, result.listing_id, recorded_at,
                 record.response_hours, record.minimum_sample, result.provider, result.model, result.stop_reason,
                 result.elapsed_ms, result.evidence_status, _json(data["counters"]), _json(data["usage"]),
                 result.error_code, result.retryable, result.retry_after_seconds),
            )
            connection.executemany(
                """INSERT INTO investigation_evidence
                   (run_id, position, call_id, tool, original_call_id, excerpt) VALUES (?, ?, ?, ?, ?, ?)""",
                ((result.run_id, index, ref.call_id, ref.tool, ref.original_call_id, _optional_json(ref.excerpt))
                 for index, ref in enumerate(result.evidence)),
            )
            connection.execute(
                """INSERT INTO investigations (run_id, facts, analysis, interpretation, decision_validation)
                   VALUES (?, ?, ?, ?, ?)""",
                (result.run_id, _json(data["facts"]), _optional_json(data["analysis"]),
                 _optional_json(data["interpretation"]), _optional_json(data["decision_validation"])),
            )
            if review is not None:
                connection.execute(
                    """INSERT INTO human_reviews (run_id, reason, evidence_call_ids, requested_at)
                       VALUES (?, ?, ?, ?)""",
                    (result.run_id, review.reason, _json(review.evidence_call_ids), recorded_at),
                )
            if follow_up is not None:
                _insert_follow_up(connection, record, follow_up, recorded_at)
        return True

    def get(self, dataset_fingerprint: str, listing_id: str, run_id: str) -> JsonObject | None:
        if not self._path.exists():
            return None
        with self._open() as connection:
            return _load(connection, dataset_fingerprint, listing_id, run_id)

    def list_run_ids(
        self, dataset_fingerprint: str, listing_id: str, *, limit: int | None = None, as_of: datetime | None = None,
    ) -> tuple[str, ...]:
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("History limit must be a positive integer.")
        if not self._path.exists():
            return ()
        # MetricsWindow and saved facts use the same UTC ISO representation.
        cutoff = as_of.astimezone(UTC).isoformat() if as_of is not None else None
        with self._open() as connection:
            return tuple(row[0] for row in connection.execute(
                """SELECT run_id FROM executions JOIN investigations USING (run_id)
                   WHERE dataset_fingerprint = ? AND listing_id = ?
                     AND (? IS NULL OR json_extract(facts, '$.window.as_of') <= ?)
                   ORDER BY sequence DESC LIMIT ?""",
                (dataset_fingerprint, listing_id, cutoff, cutoff, limit if limit is not None else -1),
            ))

    def list_reviews(self, fingerprint: str, listing_id: str) -> tuple[JsonObject, ...]:
        if not self._path.exists():
            return ()
        with self._open() as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
                return ()
            return tuple(_action_row(row) for row in connection.execute(
                _REVIEW_SELECT + " ORDER BY e.sequence DESC", (fingerprint, listing_id),
            ))

    def list_follow_ups(self, fingerprint: str, listing_id: str) -> tuple[JsonObject, ...]:
        if not self._path.exists():
            return ()
        with self._open() as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] < 3:
                return ()
            return tuple(_action_row(row) for row in connection.execute(
                """SELECT f.*, e.dataset_fingerprint, e.listing_id
                   FROM executions e JOIN follow_up_tasks f USING (run_id)
                   WHERE e.dataset_fingerprint = ? AND e.listing_id = ?
                   ORDER BY f.due_at, e.sequence""",
                (fingerprint, listing_id),
            ))

    def get_review(self, fingerprint: str, listing_id: str, run_id: str) -> JsonObject | None:
        if not self._path.exists():
            return None
        with self._open() as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
                return None
            row = connection.execute(_REVIEW_SELECT + " AND h.run_id = ?", (fingerprint, listing_id, run_id)).fetchone()
            return _action_row(row) if row is not None else None

    def resolve_review(
        self, fingerprint: str, listing_id: str, run_id: str, resolution: ReviewResolution,
    ) -> JsonObject | None:
        if not self._path.exists():
            return None
        with self._open(writable=True) as connection, write_transaction(connection):
            query = _REVIEW_SELECT + " AND h.run_id = ?"
            scope = (fingerprint, listing_id, run_id)
            row = connection.execute(query, scope).fetchone()
            if row is None:
                return None
            fields = (resolution.disposition, resolution.reviewer, resolution.note)
            if row["disposition"] is not None:
                if tuple(row[key] for key in ("disposition", "reviewer", "note")) != fields:
                    raise InvestigationConflict("Review already has a different resolution.")
                return _action_row(row)
            connection.execute(
                """UPDATE human_reviews SET disposition = ?, reviewer = ?, note = ?, resolved_at = ?
                   WHERE run_id = ? AND disposition IS NULL""",
                (*fields, datetime.now(UTC).isoformat(), run_id),
            )
            return _action_row(connection.execute(query, scope).fetchone())
