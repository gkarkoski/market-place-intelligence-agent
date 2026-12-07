"""Synthetic marketplace entities and dataset identity."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

Condition = Literal["new", "used"]
SenderRole = Literal["buyer", "seller"]
HISTORY_DAYS = 56
LISTING_COUNT = 1_000


@dataclass(frozen=True, slots=True)
class Category:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class ProductFamily:
    id: str
    category_id: str
    name: str


@dataclass(frozen=True, slots=True)
class Seller:
    id: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Listing:
    id: str
    seller_id: str
    category_id: str
    product_family_id: str
    region: str
    condition: Condition
    title: str
    description: str | None
    price_cents: int
    photo_count: int
    published_at: datetime


@dataclass(frozen=True, slots=True)
class MetricDay:
    listing_id: str
    day: date
    views: int
    observed_sales: int | None


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    listing_id: str
    buyer_key: str
    started_at: datetime


@dataclass(frozen=True, slots=True)
class Message:
    id: str
    conversation_id: str
    sender: SenderRole
    sent_at: datetime
    body: str


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    seed: int
    generator_version: int
    reference_date: date


@dataclass(frozen=True, slots=True)
class Dataset:
    identity: DatasetIdentity
    categories: tuple[Category, ...]
    product_families: tuple[ProductFamily, ...]
    sellers: tuple[Seller, ...]
    listings: tuple[Listing, ...]
    metric_days: tuple[MetricDay, ...]
    conversations: tuple[Conversation, ...]
    messages: tuple[Message, ...]
