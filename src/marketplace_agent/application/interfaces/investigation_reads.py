"""Read models for the scoped investigation tools."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from marketplace_agent.application.interfaces.marketplace import MarketplaceReader
from marketplace_agent.domain.marketplace import Listing
from marketplace_agent.domain.metrics import MetricsWindow, ResponseMetrics

Cohort = Literal["seller", "category", "segment"]


class InvestigationReadError(Exception):
    def __init__(self, *, interrupted: bool = False) -> None:
        self.interrupted = interrupted
        super().__init__("read_interrupted" if interrupted else "read_failed")


@dataclass(frozen=True, slots=True)
class CohortMetrics:
    listing_count: int
    subject_included: bool
    expected_listing_days: int
    views_covered_listing_days: int
    observed_views: int | None
    contact_rate_listing_count: int
    contact_rate_views: int
    contact_rate_buyers: int
    listings_with_eligible_replies: int
    listings_with_sla_breach: int
    replies: ResponseMetrics

    @property
    def views_per_covered_listing_day(self) -> float | None:
        if self.observed_views is None or not self.views_covered_listing_days:
            return None
        return self.observed_views / self.views_covered_listing_days

    @property
    def contact_rate(self) -> float | None:
        return self.contact_rate_buyers / self.contact_rate_views if self.contact_rate_views else None


@dataclass(frozen=True, slots=True)
class ConversationPosition:
    started_at: datetime
    id: str


@dataclass(frozen=True, slots=True)
class ConversationExcerpt:
    position: ConversationPosition
    messages: tuple[MessageExcerpt, ...]
    messages_truncated: bool


@dataclass(frozen=True, slots=True)
class MessageExcerpt:
    sender_role: str
    sent_at: datetime
    body: str
    body_truncated: bool


class InvestigationReader(MarketplaceReader, Protocol):
    def cohort_metrics(
        self, listing: Listing, window: MetricsWindow, response_hours: int, cohort: Cohort,
    ) -> CohortMetrics: ...

    def conversation_page(
        self, listing_id: str, window: MetricsWindow, after: ConversationPosition | None, count: int,
    ) -> tuple[ConversationExcerpt, ...]: ...
