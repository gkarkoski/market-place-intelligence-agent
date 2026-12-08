from marketplace_agent.application.agent.synthesis_facts import prepare_synthesis_facts
from marketplace_agent.application.interfaces.llm import ToolResult


def _facts(*, contact_rate, observed_sales, covered_days, segment_rate, sample):
    return prepare_synthesis_facts((
        ToolResult("metrics", "get_listing_metrics", {
            "contact_rate": contact_rate, "expected_days": 10, "views_covered_days": 10 if contact_rate is not None else 0,
            "observed_views": 92 if contact_rate is not None else None, "sales_covered_days": covered_days,
            "observed_sales": observed_sales, "unique_contacting_buyers": 3,
            "contact_rate_undefined_reason": "no_coverage" if contact_rate is None else None,
            "replies": {"eligible": 4, "late": 1, "no_reply": 0, "on_time_reply_rate": 0.75, "sla_breach_rate": 0.25},
        }),
        ToolResult("seller", "get_seller_metrics", {"contact_rate": 0.02, "has_other_listings": True}),
        ToolResult("groups", "get_category_metrics", {"current": {"category": {"contact_rate": 0.05},
                                                                    "segment": {"contact_rate": segment_rate}}}),
        ToolResult("prices", "get_market_comparison", {
            "subject_price_cents": 30000, "median_price_cents": 25000 if sample >= 5 else None,
            "price_deviation": 0.2 if sample >= 5 else None, "sample_size": sample, "minimum_sample": 5,
        }),
        ToolResult("rejected", "get_listing_metrics", {"error": {"code": "invalid_arguments"}}, is_error=True),
    ))


def test_facts_bind_entities_directions_coverage_and_sla_to_original_calls():
    facts, support = _facts(contact_rate=0.03, observed_sales=0, covered_days=9, segment_rate=0.03, sample=6)
    by_id = {record["call_id"]: record["payload"] for record in facts["evidence"]}
    listing = by_id["metrics"]
    assert listing["entity"] == "listing" and listing["contact_rate"] == 0.03
    assert listing["sales"] == {"observed": 0, "covered_days": 9, "expected_days": 10, "coverage": "partial"}
    assert listing["sla"] == {"eligible": 4, "late": 1, "no_reply": 0, "on_time_reply_rate": 0.75,
                              "sla_breach_rate": 0.25, "status": "breaches_observed"}
    assert [(r["reference_entity"], r["listing_contact_rate_vs_reference"], r["evidence_call_ids"])
            for r in facts["comparisons"]] == [("seller", "higher", ["metrics", "seller"]),
                                               ("category", "lower", ["metrics", "groups"]),
                                               ("segment", "equal", ["metrics", "groups"])]
    assert by_id["prices"]["listing_price_vs_median"] == "higher" and "rejected" not in by_id
    assert support == [("metrics", source) for source in ("groups", "prices", "seller")]


def test_missing_listing_coverage_never_uses_aggregate_rates_or_zero_as_a_substitute():
    facts, support = _facts(contact_rate=None, observed_sales=None, covered_days=0, segment_rate=None, sample=4)
    by_id = {record["call_id"]: record["payload"] for record in facts["evidence"]}
    listing = by_id["metrics"]
    assert listing["contact_rate"] is listing["sales"]["observed"] is listing["views"]["observed"] is None
    assert listing["contact_rate_undefined_reason"] == listing["sales"]["coverage"] == "no_coverage"
    assert by_id["seller"]["contact_rate"] == 0.02
    assert by_id["groups"]["category"]["contact_rate"] == 0.05 and by_id["groups"]["segment"]["contact_rate"] is None
    assert by_id["prices"]["availability"] == "insufficient_sample" and by_id["prices"]["median_price_cents"] is None
    assert all(item["listing_contact_rate_vs_reference"] == "unavailable" for item in facts["comparisons"])
    assert facts["conversion_assessment_basis"]["available"] is False and not support
