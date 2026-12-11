"""Review proposals and manual dispositions for one investigation."""

from dataclasses import dataclass
from enum import StrEnum

REVIEW_REASON_MAX_LENGTH = 300


@dataclass(frozen=True, slots=True)
class HumanReviewRequest:
    reason: str
    evidence_call_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > REVIEW_REASON_MAX_LENGTH:
            raise ValueError("Invalid review reason.")
        self.reason.encode("utf-8")
        ids = self.evidence_call_ids
        if (not isinstance(ids, tuple) or any(not isinstance(identifier, str) or not identifier for identifier in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("Invalid review evidence references.")


class ReviewDisposition(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class ReviewResolution:
    disposition: ReviewDisposition
    reviewer: str
    note: str

    def __post_init__(self) -> None:
        if not isinstance(self.disposition, ReviewDisposition):
            raise ValueError("Invalid review disposition.")
        for value, maximum in ((self.reviewer, 80), (self.note, 500)):
            if not isinstance(value, str) or not value.strip() or len(value) > maximum:
                raise ValueError("Provide a reviewer name and a disposition note within the allowed lengths.")
            value.encode("utf-8")
