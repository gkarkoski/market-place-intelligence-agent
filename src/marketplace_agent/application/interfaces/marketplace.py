"""Persistence ports for the marketplace CLI and seed use case."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from marketplace_agent.domain.marketplace import Dataset, DatasetIdentity, Listing, MetricDay
from marketplace_agent.domain.metrics import ComparablePrice, ConversationObservation, MetricsWindow


@dataclass(frozen=True, slots=True)
class SeedReceipt:
    identity: DatasetIdentity
    fingerprint: str
    created: bool


class DatasetConflict(ValueError):
    """The database already contains another dataset or inconsistent data."""


class MarketplaceReader(Protocol):
    def dataset_receipt(self) -> SeedReceipt: ...
    def get_listing(self, listing_id: str) -> Listing | None: ...
    def list_listings(self, limit: int) -> tuple[Listing, ...]: ...
    def metric_days(self, listing_id: str, window: MetricsWindow) -> tuple[MetricDay, ...]: ...
    def conversations(
        self, listing_id: str, window: MetricsWindow,
    ) -> tuple[ConversationObservation, ...]: ...
    def comparable_prices(self, listing: Listing, as_of: datetime) -> tuple[ComparablePrice, ...]: ...


class SyntheticDatasetWriter(Protocol):
    def seed(self, dataset: Dataset) -> SeedReceipt: ...
