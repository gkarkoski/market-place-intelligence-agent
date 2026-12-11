"""Project authorized tool results into entity-scoped facts for synthesis."""

from collections.abc import Iterable
from typing import TypeGuard

from marketplace_agent.application.interfaces.llm import JsonObject, JsonValue, ToolResult
from marketplace_agent.application.tools.history import HISTORY_TOOL


def _object(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


def _number(value: JsonValue) -> TypeGuard[int | float]:
    return type(value) in (int, float)


def _compare(subject: JsonValue, reference: JsonValue) -> str:
    if not _number(subject) or not _number(reference):
        return "unavailable"
    if subject == reference:
        return "equal"
    return "higher" if subject > reference else "lower"


def _coverage(observed: JsonValue, covered: JsonValue, expected: JsonValue) -> JsonObject:
    status = "unavailable"
    if type(covered) is int and type(expected) is int:
        if expected == 0:
            status = "no_expected_days"
        elif covered == 0:
            status = "no_coverage"
        else:
            status = "complete" if covered == expected else "partial"
    return {"observed": observed, "covered_days": covered, "expected_days": expected, "coverage": status}


def _sla(payload: JsonObject) -> JsonObject:
    replies = _object(payload.get("replies"))
    rate = replies.get("sla_breach_rate")
    status = "unavailable" if not _number(rate) else "no_breaches" if rate == 0 else "breaches_observed"
    return {"eligible": replies.get("eligible"), "late": replies.get("late"), "no_reply": replies.get("no_reply"),
            "on_time_reply_rate": replies.get("on_time_reply_rate"), "sla_breach_rate": rate, "status": status}


def _listing_metrics(payload: JsonObject) -> JsonObject:
    expected = payload.get("expected_days")
    return {"entity": "listing", "unique_contacting_buyers": payload.get("unique_contacting_buyers"),
            "contact_rate": payload.get("contact_rate"),
            "contact_rate_undefined_reason": payload.get("contact_rate_undefined_reason"),
            "views": _coverage(payload.get("observed_views"), payload.get("views_covered_days"), expected),
            "sales": _coverage(payload.get("observed_sales"), payload.get("sales_covered_days"), expected),
            "sla": _sla(payload)}


def _cohort(entity: str, payload: JsonObject) -> JsonObject:
    return {"entity": entity, "contact_rate": payload.get("contact_rate"), "listing_count": payload.get("listing_count"),
            "subject_included": payload.get("subject_included"), "views_per_covered_listing_day": payload.get("views_per_covered_listing_day"),
            "views_coverage": _coverage(payload.get("observed_views"), payload.get("views_covered_listing_days"),
                                        payload.get("expected_listing_days")), "sla": _sla(payload)}


def _market(payload: JsonObject) -> JsonObject:
    sample, minimum = payload.get("sample_size"), payload.get("minimum_sample")
    price, median = payload.get("subject_price_cents"), payload.get("median_price_cents")
    status = "available" if _number(median) else "unavailable"
    if type(sample) is int and type(minimum) is int and sample < minimum:
        status = "insufficient_sample"
    return {"entity": "comparable_price_sample", "sample_size": sample, "minimum_sample": minimum,
            "distinct_seller_count": payload.get("distinct_seller_count"), "price_basis": payload.get("price_basis"),
            "currency": payload.get("currency"),
            "subject_price_cents": price, "median_price_cents": median, "price_deviation": payload.get("price_deviation"),
            "availability": status, "listing_price_vs_median": _compare(price, median) if status == "available" else "unavailable"}


def prepare_synthesis_facts(results: Iterable[ToolResult]) -> tuple[JsonObject, list[tuple[str, str]]]:
    evidence: list[JsonObject] = []
    cohorts: list[tuple[str, JsonObject]] = []
    listing_id = None
    listing: JsonObject = {}
    context_ids: set[str] = set()
    for result in results:
        if result.is_error or result.name == HISTORY_TOOL:
            continue
        call_id, payload = result.call_id, result.payload
        if result.name == "get_listing_metrics":
            listing_id, listing = call_id, _listing_metrics(payload)
            payload = listing
        elif result.name == "get_seller_metrics":
            payload = {**_cohort("seller", payload), "has_other_listings": payload.get("has_other_listings")}
            cohorts.append((call_id, payload))
        elif result.name == "get_category_metrics":
            current = _object(payload.get("current"))
            payload = {entity: _cohort(entity, _object(current.get(entity))) for entity in ("category", "segment")}
            cohorts.extend((call_id, _object(cohort)) for cohort in payload.values())
        elif result.name == "get_market_comparison":
            payload = _market(payload)
            if payload["listing_price_vs_median"] != "unavailable":
                context_ids.add(call_id)
        elif result.name == "get_conversations":
            payload = {key: value for key, value in payload.items() if key != "next_cursor"}
        evidence.append({"call_id": call_id, "tool": result.name, "payload": payload})

    comparisons: list[JsonObject] = []
    if listing_id is not None:
        for call_id, cohort in cohorts:
            contact_direction = _compare(listing.get("contact_rate"), cohort.get("contact_rate"))
            comparisons.append({"reference_entity": cohort["entity"], "listing_contact_rate_vs_reference": contact_direction,
                                "listing_on_time_reply_rate_vs_reference": _compare(
                                    _object(listing.get("sla")).get("on_time_reply_rate"),
                                    _object(cohort.get("sla")).get("on_time_reply_rate")),
                                "evidence_call_ids": [listing_id, call_id]})
            if contact_direction != "unavailable" and (cohort["entity"] != "seller" or cohort.get("has_other_listings") is True):
                context_ids.add(call_id)
    support = ([(listing_id, call_id) for call_id in sorted(context_ids)]
               if listing_id is not None and _number(listing.get("contact_rate")) else [])
    return {"evidence": evidence, "comparisons": comparisons,
            "conversion_assessment_basis": {"available": bool(support), "listing_metrics_call_id": listing_id,
                                            "reference_call_ids": [pair[1] for pair in support]}}, support
