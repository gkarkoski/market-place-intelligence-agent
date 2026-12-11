"""Durable terminal results. This port is never exposed as a model tool."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from marketplace_agent.application.agent.contracts import InvestigationResult
from marketplace_agent.application.interfaces.llm import JsonObject


class InvestigationStorageError(Exception):
    """The terminal result could not be stored or read safely."""


class InvestigationConflict(InvestigationStorageError):
    """An existing run ID identifies a different result or scope."""


@dataclass(frozen=True, slots=True)
class InvestigationRecord:
    dataset_fingerprint: str
    response_hours: int
    minimum_sample: int
    result: InvestigationResult


class InvestigationStore(Protocol):
    def save(self, record: InvestigationRecord) -> bool:
        """Return True on insert, False on identical replay. Reject conflicting reuse."""
        ...

    def get(self, dataset_fingerprint: str, listing_id: str, run_id: str) -> JsonObject | None:
        """Return the durable snapshot only within the requested listing and dataset."""
        ...

    def list_run_ids(
        self, dataset_fingerprint: str, listing_id: str, *, limit: int | None = None, as_of: datetime | None = None,
    ) -> tuple[str, ...]:
        """Return newest commits first, optionally bounded by count and analysis cutoff."""
        ...
