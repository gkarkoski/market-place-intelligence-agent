"""Audit persisted facts and separately exported labels for a generated dataset."""

import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from statistics import median

from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.application.marketplace_queries import read_listing_snapshot
from marketplace_agent.domain.marketplace import HISTORY_DAYS, LISTING_COUNT
from marketplace_agent.domain.metrics import (
    DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS, MetricsWindow, ResponseMetrics, utc_midnight,
)
from marketplace_agent.infrastructure.persistence.integrity import temporal_violations
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace, dataset_fingerprint
from marketplace_agent.infrastructure.synthetic.marketplace import SCENARIO_COUNTS


def _price_distribution(values: list[int]) -> dict[str, int | float]:
    return {"count": len(values), "min_cents": min(values), "median_cents": median(values),
            "max_cents": max(values)}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _scenario_counts(ground_truth: dict[str, object], listing_ids: set[str], fingerprint: str) -> Counter[str]:
    if ground_truth.get("fingerprint") != fingerprint:
        raise DatasetConflict("Evaluation labels do not match the runtime dataset fingerprint.")
    labels = ground_truth.get("labels")
    if not isinstance(labels, list):
        raise DatasetConflict("The evaluation file is missing labels.")
    scenarios: Counter[str] = Counter()
    ids = set()
    for label in labels:
        if not isinstance(label, dict) or not isinstance(label.get("listing_id"), str) or not isinstance(
            label.get("primary_scenario"), str,
        ):
            raise DatasetConflict("The evaluation file contains an invalid label.")
        scenarios[label["primary_scenario"]] += 1
        ids.add(label["listing_id"])
    if ids != listing_ids or len(ids) != len(labels):
        raise DatasetConflict("Expected one evaluation label for each persisted listing.")
    return scenarios


def audit_dataset(connection: sqlite3.Connection, ground_truth: dict[str, object]) -> dict[str, object]:
    repository = SQLiteMarketplace(connection)
    receipt = repository.dataset_receipt()
    if dataset_fingerprint(connection, receipt.identity) != receipt.fingerprint:
        raise DatasetConflict("Stored rows differ from the dataset fingerprint.")
    listings = repository.list_listings(LISTING_COUNT)
    scenarios = _scenario_counts(ground_truth, {listing.id for listing in listings}, receipt.fingerprint)
    end = receipt.identity.reference_date
    window = MetricsWindow(end - timedelta(days=HISTORY_DAYS), end, utc_midnight(end))
    snapshots = [read_listing_snapshot(repository, entry.id, window) for entry in listings]
    metrics = [item.metrics for item in snapshots]
    responses = ResponseMetrics(
        eligible=sum(row.replies.eligible for row in metrics),
        on_time=sum(row.replies.on_time for row in metrics),
        late=sum(row.replies.late for row in metrics),
        no_reply=sum(row.replies.no_reply for row in metrics),
        not_yet_eligible=sum(row.replies.not_yet_eligible for row in metrics),
    )
    contact_metrics = [row for row in metrics if row.contact_rate is not None]
    undefined_reasons = Counter(row.contact_rate_undefined_reason for row in metrics
                                if row.contact_rate_undefined_reason is not None)
    views_with_rate = sum(row.observed_views or 0 for row in contact_metrics)
    buyers_with_rate = sum(row.unique_contacting_buyers for row in contact_metrics)
    days_expected = sum(row.expected_days for row in metrics)
    view_days = sum(row.views_covered_days for row in metrics)
    sale_days = sum(row.sales_covered_days for row in metrics)

    categories: dict[str, list[int]] = defaultdict(list)
    families: Counter[str] = Counter()
    segments: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    seller_counts = Counter(listing.seller_id for listing in listings)
    for listing in listings:
        categories[listing.category_id].append(listing.price_cents)
        families[listing.product_family_id] += 1
        segments[listing.product_family_id, listing.condition, listing.region].append(listing.price_cents)

    counts = {table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in (
        "listings", "sellers", "categories", "product_families", "conversations", "messages", "listing_metric_days",
    )}
    fk_violations = len(connection.execute("PRAGMA foreign_key_check").fetchall())
    checks = temporal_violations(connection, end)
    integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    return {
        "fingerprint": receipt.fingerprint,
        "window": {
            "start": window.start.isoformat(), "end": window.end.isoformat(), "as_of": window.as_of.isoformat(),
            "response_sla_hours": DEFAULT_RESPONSE_HOURS, "min_comparable_sample": DEFAULT_MIN_COMPARABLES,
        },
        "counts": counts,
        "listings_by_category": {key: len(values) for key, values in sorted(categories.items())},
        "listings_by_seller": dict(sorted(seller_counts.items())),
        "seller_size_histogram": dict(sorted(Counter(seller_counts.values()).items())),
        "product_family_sizes": dict(sorted(families.items())),
        "comparable_group_count": len(segments),
        "comparable_group_size_histogram": dict(sorted(Counter(map(len, segments.values())).items())),
        "listings_with_insufficient_comparables": sum(item.price_benchmark.median_price_cents is None for item in snapshots),
        "primary_scenarios": dict(sorted(scenarios.items())),
        "prices_by_category": {key: _price_distribution(prices) for key, prices in sorted(categories.items())},
        "prices_by_comparable_segment": [
            {"product_family_id": family, "condition": condition, "region": region, **_price_distribution(prices)}
            for (family, condition, region), prices in sorted(segments.items())
        ],
        "contacts": {
            "observed_views": sum(row.observed_views or 0 for row in metrics),
            "listings_with_defined_contact_rate": len(contact_metrics),
            "undefined_contact_rate_reasons": dict(sorted(undefined_reasons.items())),
            "buyers_in_defined_rates": buyers_with_rate, "views_in_defined_rates": views_with_rate,
            "pooled_contact_rate": _ratio(buyers_with_rate, views_with_rate),
            "median_listing_contact_rate": median([row.contact_rate for row in contact_metrics
                                                    if row.contact_rate is not None]) if contact_metrics else None,
        },
        "responses": asdict(responses),
        "coverage": {"expected_listing_days": days_expected, "view_days": view_days, "sale_days": sale_days,
                     "view_coverage_rate": _ratio(view_days, days_expected),
                     "sales_coverage_rate": _ratio(sale_days, days_expected),
                     "sales_observed": sum(row.observed_sales or 0 for row in metrics),
                     "global_days_with_view_records": connection.execute(
                         "SELECT count(DISTINCT day_utc) FROM listing_metric_days"
                     ).fetchone()[0]},
        "missing_and_zero": {
            "missing_view_days": days_expected - view_days,
            "missing_sales_days": days_expected - sale_days,
            "stored_days_with_null_sales": view_days - sale_days,
            "listings_without_description": sum(listing.description is None for listing in listings),
            "listings_with_zero_photos": sum(listing.photo_count == 0 for listing in listings),
            "days_with_zero_views": connection.execute("SELECT count(*) FROM listing_metric_days WHERE views = 0").fetchone()[0],
            "days_with_zero_sales": connection.execute(
                "SELECT count(*) FROM listing_metric_days WHERE observed_sales = 0"
            ).fetchone()[0],
        },
        "integrity": {"sqlite": integrity, "foreign_key_violations": fk_violations,
                      "temporal_violations": checks, "approved_scenario_counts_match": scenarios == SCENARIO_COUNTS,
                      "approved_entity_counts_match": (counts["listings"], counts["sellers"], counts["categories"]) == (1_000, 250, 8)},
    }
