"""A request to investigate the same listing on a future UTC date."""

from dataclasses import dataclass
from datetime import date

FOLLOW_UP_REASON_MAX_LENGTH = 300


@dataclass(frozen=True, slots=True)
class FollowUpRequest:
    reason: str
    evidence_call_ids: tuple[str, ...]
    due_date: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > FOLLOW_UP_REASON_MAX_LENGTH:
            raise ValueError("Invalid follow-up reason.")
        self.reason.encode("utf-8")
        ids = self.evidence_call_ids
        if (not isinstance(ids, tuple) or any(not isinstance(identifier, str) or not identifier for identifier in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("Invalid follow-up evidence references.")
        if not isinstance(self.due_date, str) or date.fromisoformat(self.due_date).isoformat() != self.due_date:
            raise ValueError("Use a calendar date in YYYY-MM-DD format.")
