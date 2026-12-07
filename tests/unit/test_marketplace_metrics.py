from datetime import UTC, date, datetime, timedelta

import pytest

from marketplace_agent.domain.marketplace import Conversation, Listing, MetricDay
from marketplace_agent.domain.metrics import (
    ComparablePrice, ContactRateUndefinedReason, ConversationObservation, MetricsWindow, ResponseMetrics,
    calculate_listing_metrics, calculate_price_benchmark, calculate_response_metrics,
)

_DAY = date(2026, 11, 1)
_START = datetime(2026, 11, 1, tzinfo=UTC)
_LISTING = Listing("listing", "seller", "category", "family", "Curitiba (PR)", "used",
                   "Cadeira", None, 12000, 0, _START)


def _contact(buyer: str, offset: timedelta, reply_after: timedelta | None = None) -> ConversationObservation:
    started = _START + offset
    return ConversationObservation(
        Conversation(f"{buyer}-{offset}", _LISTING.id, buyer, started),
        started + reply_after if reply_after is not None else None,
    )


def test_window_deduplicates_buyers_and_excludes_future_days() -> None:
    window = MetricsWindow(_DAY, _DAY + timedelta(days=2), _START + timedelta(days=2, hours=5))
    days = (MetricDay("listing", _DAY, 15, 0), MetricDay("listing", _DAY + timedelta(days=1), 5, None),
            MetricDay("listing", _DAY + timedelta(days=2), 1000, 100))
    contacts = (_contact("a", timedelta(hours=1)), _contact("a", timedelta(days=1)),
                _contact("b", timedelta(days=1, hours=5)), _contact("future", timedelta(days=2)))
    metrics = calculate_listing_metrics(_LISTING, window, days, contacts, response_hours=48)
    assert metrics.observed_views == 20
    assert metrics.observed_sales == 0
    assert metrics.sales_covered_days == 1
    assert metrics.unique_contacting_buyers == 2
    assert metrics.contact_rate == pytest.approx(0.10)
    assert metrics.contact_rate_undefined_reason is None


def test_missing_view_days_and_observed_zero_are_distinct() -> None:
    window = MetricsWindow(_DAY, _DAY + timedelta(days=2), _START + timedelta(days=2))
    missing = calculate_listing_metrics(_LISTING, window, (), (), response_hours=48)
    partial = calculate_listing_metrics(_LISTING, window, (MetricDay("listing", _DAY, 15, None),), (), 48)
    zero = calculate_listing_metrics(_LISTING, window, (MetricDay("listing", _DAY, 0, 0),
        MetricDay("listing", _DAY + timedelta(days=1), 0, 0)), (), 48)
    assert missing.observed_views is missing.observed_sales is missing.contact_rate is None
    assert missing.views_covered_days == 0
    assert missing.contact_rate_undefined_reason is ContactRateUndefinedReason.NO_COVERAGE
    assert partial.observed_views == 15 and partial.contact_rate is None
    assert partial.contact_rate_undefined_reason is ContactRateUndefinedReason.PARTIAL_COVERAGE
    assert zero.views_covered_days == 2 and zero.observed_views == zero.observed_sales == 0
    assert zero.contact_rate is None and zero.replies.unanswered_rate is None
    assert zero.contact_rate_undefined_reason is ContactRateUndefinedReason.ZERO_VIEWS
    assert zero.replies.on_time_reply_rate is zero.replies.late_reply_rate is zero.replies.sla_breach_rate is None


def test_no_expected_days_takes_precedence_over_missing_coverage() -> None:
    window = MetricsWindow(_DAY - timedelta(days=2), _DAY, _START)
    result = calculate_listing_metrics(_LISTING, window, (), (), response_hours=48)
    assert result.expected_days == result.views_covered_days == 0
    assert result.contact_rate is None
    assert result.contact_rate_undefined_reason is ContactRateUndefinedReason.NO_EXPECTED_DAYS


def test_missing_day_preserves_buyers_without_using_partial_views_as_denominator() -> None:
    window = MetricsWindow(_DAY, _DAY + timedelta(days=2), _START + timedelta(days=2))
    days = (MetricDay("listing", _DAY, 15, None),)
    contacts = (_contact("same", timedelta(hours=1)), _contact("same", timedelta(days=1)),
                _contact("uncovered", timedelta(days=1, hours=1)))
    result = calculate_listing_metrics(_LISTING, window, days, contacts, response_hours=48)
    assert result.unique_contacting_buyers == 2 and result.observed_views == 15
    assert result.contact_rate is None
    assert result.contact_rate_undefined_reason is ContactRateUndefinedReason.PARTIAL_COVERAGE
    partial_zero = calculate_listing_metrics(_LISTING, window, (MetricDay("listing", _DAY, 0, None),), (), 48)
    assert partial_zero.observed_views == 0
    assert partial_zero.contact_rate_undefined_reason is ContactRateUndefinedReason.PARTIAL_COVERAGE


def test_response_sla_uses_matured_conversations_and_cutoff() -> None:
    contacts = (
        _contact("boundary", timedelta(hours=1), timedelta(hours=48)),
        _contact("late", timedelta(hours=2), timedelta(hours=50)),
        _contact("unanswered", timedelta(hours=3)),
        _contact("after-cutoff", timedelta(hours=4), timedelta(days=4)),
        _contact("pending", timedelta(days=2, hours=1)),
        _contact("outside-window", timedelta(days=3)),
    )
    window = MetricsWindow(_DAY, _DAY + timedelta(days=3), _START + timedelta(days=3))
    result = calculate_response_metrics(contacts, window, response_hours=48)
    assert (result.eligible, result.on_time, result.late, result.no_reply, result.not_yet_eligible) == (4, 1, 1, 2, 1)
    assert result.on_time_reply_rate == pytest.approx(0.25)
    assert result.late_reply_rate == pytest.approx(0.25)
    assert result.unanswered_rate == pytest.approx(0.50)
    assert result.sla_breach_rate == pytest.approx(0.75)
    assert calculate_response_metrics(contacts, window, response_hours=24).on_time == 0


@pytest.mark.parametrize(("cutoff_offset", "eligible"), [(-1, 0), (0, 0), (1, 1)])
def test_deadline_must_strictly_precede_cutoff(cutoff_offset: int, eligible: int) -> None:
    due = _START + timedelta(days=2, hours=1)
    window = MetricsWindow(_DAY, due.date(), due + timedelta(seconds=cutoff_offset))
    early_reply = _contact("early", timedelta(hours=1), timedelta(hours=2))
    result = calculate_response_metrics((early_reply,), window, response_hours=48)
    assert (result.eligible, result.on_time, result.no_reply, result.not_yet_eligible) == (eligible, eligible, 0, 1 - eligible)
    assert result.sla_breach_rate == (0.0 if eligible else None)


@pytest.mark.parametrize(("reply_offset", "on_time"), [(-1, 1), (0, 1), (1, 0)])
def test_visible_replies_at_deadline_are_on_time(reply_offset: int, on_time: int) -> None:
    window = MetricsWindow(_DAY, _DAY + timedelta(days=2), _START + timedelta(days=3))
    reply = _contact("buyer", timedelta(hours=1), timedelta(hours=48, seconds=reply_offset))
    result = calculate_response_metrics((reply,), window, response_hours=48)
    assert (result.eligible, result.on_time, result.late, result.no_reply) == (1, on_time, 1 - on_time, 0)


@pytest.mark.parametrize(("reply_offset", "visible"), [(-1, 1), (0, 0), (1, 0)])
def test_reply_at_or_after_cutoff_is_invisible(reply_offset: int, visible: int) -> None:
    window = MetricsWindow(_DAY, _DAY + timedelta(days=3), _START + timedelta(days=3))
    reply = _contact("buyer", timedelta(hours=1), timedelta(hours=71, seconds=reply_offset))
    result = calculate_response_metrics((reply,), window, response_hours=48)
    assert (result.eligible, result.late, result.no_reply) == (1, visible, 1 - visible)
    assert result.sla_breach_rate == 1.0


def test_response_counts_must_partition_eligible_conversations() -> None:
    with pytest.raises(ValueError, match="partition eligible conversations"):
        ResponseMetrics(eligible=1, on_time=1, late=1, no_reply=0, not_yet_eligible=0)


def test_cutoff_rejects_days_that_are_not_complete() -> None:
    with pytest.raises(ValueError, match="ending at or before"):
        MetricsWindow(_DAY, _DAY + timedelta(days=2), _START + timedelta(days=1, hours=12))
    with pytest.raises(ValueError, match="UTC"):
        MetricsWindow(_DAY, _DAY + timedelta(days=1), datetime(2026, 11, 2))


def test_price_benchmark_requires_sample_size_and_positive_denominator() -> None:
    peers = (ComparablePrice(9000, "s1"), ComparablePrice(11000, "s1"), ComparablePrice(10000, "s2"))
    insufficient = calculate_price_benchmark(_LISTING, peers[:2], 3, _START)
    zero = calculate_price_benchmark(_LISTING, (ComparablePrice(0, "s1"),) * 3, 3, _START)
    ready = calculate_price_benchmark(_LISTING, peers, 3, _START)
    assert insufficient.sample_size == 2 and insufficient.distinct_seller_count == 1
    assert insufficient.median_price_cents is insufficient.price_deviation is None
    assert zero.median_price_cents == 0 and zero.price_deviation is None
    assert ready.median_price_cents == 10000 and ready.price_deviation == pytest.approx(0.20)
    assert ready.sample_size == 3 and ready.distinct_seller_count == 2
    assert ready.criteria.excluded_listing_id == _LISTING.id
    assert ready.as_of == _START and ready.price_basis == "static_snapshot_asking_prices"
