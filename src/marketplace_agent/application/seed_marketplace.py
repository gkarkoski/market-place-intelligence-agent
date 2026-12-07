"""Seed the runtime dataset before exporting separately scoped evaluation data."""

from collections.abc import Callable
from dataclasses import asdict, dataclass

from marketplace_agent.application.interfaces.marketplace import (
    MarketplaceReader, SeedReceipt, SyntheticDatasetWriter,
)
from marketplace_agent.application.marketplace_queries import (
    ListingSnapshot, default_window, metrics_payload, price_benchmark_payload, read_listing_snapshot,
)
from marketplace_agent.domain.marketplace import Dataset
from marketplace_agent.domain.metrics import DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS


@dataclass(frozen=True, slots=True)
class EvaluationLabel:
    listing_id: str
    primary_scenario: str
    injected_factors: tuple[str, ...]
    unsupported_conclusions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SeedBundle:
    dataset: Dataset
    labels: tuple[EvaluationLabel, ...]


def listing_evidence(snapshot: ListingSnapshot) -> dict[str, object]:
    return {
        "price_cents": snapshot.listing.price_cents,
        "description_present": bool(snapshot.listing.description),
        "photo_count": snapshot.listing.photo_count,
        "metrics": metrics_payload(snapshot.metrics),
        "price_benchmark": price_benchmark_payload(snapshot.price_benchmark),
    }


def seed_marketplace(
    bundle: SeedBundle, writer: SyntheticDatasetWriter, reader: MarketplaceReader,
    export: Callable[[dict[str, object]], None],
) -> SeedReceipt:
    listing_ids = {entry.id for entry in bundle.dataset.listings}
    label_ids = {entry.listing_id for entry in bundle.labels}
    if listing_ids != label_ids or len(bundle.labels) != len(label_ids):
        raise ValueError("Expected one evaluation label for each listing.")
    receipt = writer.seed(bundle.dataset)
    window = default_window(receipt.identity.reference_date)
    labels = []
    for label in sorted(bundle.labels, key=lambda entry: entry.listing_id):
        snapshot = read_listing_snapshot(reader, label.listing_id, window)
        labels.append({**asdict(label), "observable_evidence": listing_evidence(snapshot)})
    export({
        "fingerprint": receipt.fingerprint,
        "seed": receipt.identity.seed,
        "generator_version": receipt.identity.generator_version,
        "reference_date": receipt.identity.reference_date.isoformat(),
        "evidence_window": {
            "start": window.start.isoformat(), "end": window.end.isoformat(), "as_of": window.as_of.isoformat(),
            "response_sla_hours": DEFAULT_RESPONSE_HOURS, "min_comparable_sample": DEFAULT_MIN_COMPARABLES,
        },
        "labels": labels,
    })
    return receipt
