"""Read-only marketplace queries composed from repository ports."""

from dataclasses import asdict, dataclass
from datetime import date, timedelta

from marketplace_agent.application.interfaces.marketplace import MarketplaceReader
from marketplace_agent.domain.marketplace import Listing
from marketplace_agent.domain.metrics import (
    DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS, ListingMetrics, MetricsWindow, PriceBenchmark,
    calculate_listing_metrics, calculate_price_benchmark, utc_midnight,
)

DEFAULT_WINDOW_DAYS = 28


@dataclass(frozen=True, slots=True)
class ListingSnapshot:
    listing: Listing
    metrics: ListingMetrics
    price_benchmark: PriceBenchmark


def metrics_payload(metrics: ListingMetrics) -> dict[str, object]:
    payload = asdict(metrics)
    if metrics.contact_rate_undefined_reason is None:
        del payload["contact_rate_undefined_reason"]
    return payload


def price_benchmark_payload(benchmark: PriceBenchmark) -> dict[str, object]:
    return {**asdict(benchmark), "as_of": benchmark.as_of.isoformat()}


def default_window(reference_date: date) -> MetricsWindow:
    return MetricsWindow(reference_date - timedelta(days=DEFAULT_WINDOW_DAYS),
                         reference_date, utc_midnight(reference_date))


def read_listing_snapshot(
    repository: MarketplaceReader, listing_id: str, window: MetricsWindow, *,
    response_hours: int = DEFAULT_RESPONSE_HOURS, minimum_sample: int = DEFAULT_MIN_COMPARABLES,
) -> ListingSnapshot:
    reference_date = repository.dataset_receipt().identity.reference_date
    if window.as_of > utc_midnight(reference_date):
        raise ValueError("The analysis cutoff exceeds the dataset snapshot.")
    listing = repository.get_listing(listing_id)
    if listing is None or listing.published_at >= window.as_of:
        raise ValueError("Listing is unavailable at the requested cutoff.")
    metrics = calculate_listing_metrics(
        listing, window, repository.metric_days(listing_id, window),
        repository.conversations(listing_id, window), response_hours,
    )
    benchmark = calculate_price_benchmark(
        listing, repository.comparable_prices(listing, window.as_of), minimum_sample, window.as_of,
    )
    return ListingSnapshot(listing, metrics, benchmark)
