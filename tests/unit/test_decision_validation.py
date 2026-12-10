import pytest

from marketplace_agent.application.agent.contracts import DecisionStatus, EvidenceProposal, FactCheck, InvestigationInterpretation
from marketplace_agent.application.agent.decision_validation import review_decisions
from marketplace_agent.application.agent.synthesis_facts import prepare_synthesis_facts
from marketplace_agent.application.interfaces.llm import ToolResult


@pytest.mark.parametrize(("field", "expected", "citation", "reason"), [
    ("category.contact_rate", 0.0440501497729249, "groups", "matched_with_tolerance"),
    ("segment.contact_rate", 0.0422074800499951, "groups", "matched_with_tolerance"),
    ("listing.contact_rate", 0, "listing", "matched_with_tolerance"),
    ("category.contact_rate", 0.04405, "groups", "contradicts_fact"),
    ("category.contact_rate", 10**400, "groups", "contradicts_fact"),
    ("category.contact_rate", 0.0440501497729249, "listing", "missing_fact_citation"),
    ("listing.views.observed", 123.000000000001, "listing", "contradicts_fact"),
    ("comparable_price_sample.subject_price_cents", 10**12 + 1, "price", "contradicts_fact"),
    ("seller.has_other_listings", 1, "seller", "contradicts_fact"),
    ("comparison.category.listing_contact_rate_vs_reference", "higher", "groups", "contradicts_fact"),
])
def test_rounding_tolerance_is_limited_to_continuous_cited_metrics(field, expected, citation, reason):
    facts, _ = prepare_synthesis_facts((
        ToolResult("listing", "get_listing_metrics", {"contact_rate": 1e-16, "observed_views": 123}),
        ToolResult("groups", "get_category_metrics", {"current": {
            "category": {"contact_rate": 0.04405014977292492},
            "segment": {"contact_rate": 0.042207480049995194},
        }}),
        ToolResult("price", "get_market_comparison", {"subject_price_cents": 10**12}),
        ToolResult("seller", "get_seller_metrics", {"has_other_listings": True}),
    ))
    citations = ("listing", "groups") if field.startswith("comparison.") else (citation,)
    proposal = EvidenceProposal("Review the metric.", citations, (FactCheck(field, expected),))
    review, = review_decisions(facts, InvestigationInterpretation((proposal,), ())).hypotheses
    status = DecisionStatus.SUPPORTED if reason == "matched_with_tolerance" else DecisionStatus.NOT_SUPPORTED
    assert review.basis_status is review.checks[0].status is status
    assert review.checks[0].reason == reason
