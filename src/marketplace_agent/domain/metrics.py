"""Date-aligned metrics and price comparisons at a fixed analysis cutoff."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from statistics import median

from marketplace_agent.domain.marketplace import Condition, Conversation, Listing, MetricDay

DEFAULT_RESPONSE_HOURS = 48
DEFAULT_MIN_COMPARABLES = 5


def utc_midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, UTC)


@dataclass(frozen=True, slots=True)
class MetricsWindow:
    start: date
    end: date
    as_of: datetime

    def __post_init__(self) -> None:
        if self.as_of.utcoffset() != timedelta(0):
            raise ValueError("The analysis cutoff must be in UTC.")
        if self.start >= self.end or utc_midnight(self.end) > self.as_of:
            raise ValueError("Use a nonempty UTC day window ending at or before the cutoff.")


@dataclass(frozen=True, slots=True)
class ConversationObservation:
    conversation: Conversation
    first_seller_reply_at: datetime | None


@dataclass(frozen=True, slots=True)
class ResponseMetrics:
    eligible: int
    on_time: int
    late: int
    no_reply: int
    not_yet_eligible: int
    on_time_reply_rate: float | None = field(init=False)
    late_reply_rate: float | None = field(init=False)
    unanswered_rate: float | None = field(init=False)
    sla_breach_rate: float | None = field(init=False)

    def __post_init__(self) -> None:
        if min(self.on_time, self.late, self.no_reply, self.not_yet_eligible) < 0 or (
            self.eligible != self.on_time + self.late + self.no_reply
        ):
            raise ValueError("Response counts must be nonnegative and partition eligible conversations.")
        for name, count in (
            ("on_time_reply_rate", self.on_time),
            ("late_reply_rate", self.late),
            ("unanswered_rate", self.no_reply),
            ("sla_breach_rate", self.late + self.no_reply),
        ):
            object.__setattr__(self, name, count / self.eligible if self.eligible else None)


class ContactRateUndefinedReason(StrEnum):
    NO_EXPECTED_DAYS = "no_expected_days"
    NO_COVERAGE = "no_coverage"
    PARTIAL_COVERAGE = "partial_coverage"
    ZERO_VIEWS = "zero_views"


@dataclass(frozen=True, slots=True)
class ListingMetrics:
    expected_days: int
    views_covered_days: int
    sales_covered_days: int
    observed_views: int | None
    observed_sales: int | None
    unique_contacting_buyers: int
    contact_rate: float | None
    contact_rate_undefined_reason: ContactRateUndefinedReason | None
    replies: ResponseMetrics


@dataclass(frozen=True, slots=True)
class ComparablePrice:
    price_cents: int
    seller_id: str


@dataclass(frozen=True, slots=True)
class ComparableCriteria:
    product_family_id: str
    category_id: str
    condition: Condition
    region: str
    excluded_listing_id: str


@dataclass(frozen=True, slots=True)
class PriceBenchmark:
    sample_size: int
    distinct_seller_count: int
    criteria: ComparableCriteria
    as_of: datetime
    median_price_cents: float | None
    price_deviation: float | None
    price_basis: str = field(default="static_snapshot_asking_prices", init=False)


def calculate_price_benchmark(
    listing: Listing, comparable_prices: Sequence[ComparablePrice], minimum_sample: int, as_of: datetime,
) -> PriceBenchmark:
    if minimum_sample < 1:
        raise ValueError("Minimum comparable sample must be positive.")
    size = len(comparable_prices)
    midpoint = float(median(row.price_cents for row in comparable_prices)) if size >= minimum_sample else None
    return PriceBenchmark(
        sample_size=size,
        distinct_seller_count=len({row.seller_id for row in comparable_prices}),
        criteria=ComparableCriteria(
            listing.product_family_id, listing.category_id, listing.condition, listing.region, listing.id,
        ),
        as_of=as_of,
        median_price_cents=midpoint,
        price_deviation=(listing.price_cents - midpoint) / midpoint if midpoint and midpoint > 0 else None,
    )


def calculate_response_metrics(
    observations: Sequence[ConversationObservation], window: MetricsWindow, response_hours: int,
) -> ResponseMetrics:
    if not 1 <= response_hours <= 24 * 56:
        raise ValueError("Response SLA must be between 1 and 1344 hours.")
    eligible = on_time = late = no_reply = not_yet_eligible = 0
    for observation in observations:
        started = observation.conversation.started_at
        if not utc_midnight(window.start) <= started < utc_midnight(window.end):
            continue
        due = started + timedelta(hours=response_hours)
        if due >= window.as_of:
            not_yet_eligible += 1
            continue
        eligible += 1
        reply = observation.first_seller_reply_at
        if reply is None or reply >= window.as_of:
            no_reply += 1
        elif reply <= due:
            on_time += 1
        else:
            late += 1
    return ResponseMetrics(eligible, on_time, late, no_reply, not_yet_eligible)


def _contact_rate_undefined_reason(
    expected_days: int, covered_days: int, observed_views: int | None,
) -> ContactRateUndefinedReason | None:
    if not expected_days:
        return ContactRateUndefinedReason.NO_EXPECTED_DAYS
    if not covered_days:
        return ContactRateUndefinedReason.NO_COVERAGE
    if covered_days != expected_days:
        return ContactRateUndefinedReason.PARTIAL_COVERAGE
    if not observed_views:
        return ContactRateUndefinedReason.ZERO_VIEWS
    return None


def calculate_listing_metrics(
    listing: Listing, window: MetricsWindow, metric_days: Sequence[MetricDay],
    observations: Sequence[ConversationObservation], response_hours: int,
) -> ListingMetrics:
    # A listing published after midnight has no full-day denominator on that date.
    first_day = listing.published_at.date()
    if listing.published_at > utc_midnight(first_day):
        first_day += timedelta(days=1)
    start = max(first_day, window.start)
    effective_start = utc_midnight(start)
    end = utc_midnight(window.end)
    rows = [row for row in metric_days if start <= row.day < window.end]
    sales = [row.observed_sales for row in rows if row.observed_sales is not None]
    expected_days = max(0, (window.end - start).days)
    views = sum(row.views for row in rows) if rows else None
    buyers = {row.conversation.buyer_key for row in observations
              if effective_start <= row.conversation.started_at < end}
    undefined_reason = _contact_rate_undefined_reason(expected_days, len(rows), views)
    return ListingMetrics(
        expected_days=expected_days, views_covered_days=len(rows), sales_covered_days=len(sales),
        observed_views=views, observed_sales=sum(sales) if sales else None,
        unique_contacting_buyers=len(buyers),
        contact_rate=len(buyers) / views if views and undefined_reason is None else None,
        contact_rate_undefined_reason=undefined_reason,
        replies=calculate_response_metrics(observations, window, response_hours),
    )
