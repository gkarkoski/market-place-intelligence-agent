"""Check explicit factual premises against the run's deterministic facts."""

from collections.abc import Iterator
from math import isclose

from marketplace_agent.application.agent.contracts import (
    DecisionReview, DecisionStatus, DecisionValidation, EvidenceProposal, FactCheck, FactCheckResult,
    InvestigationInterpretation, RejectedFactCheck,
)
from marketplace_agent.application.interfaces.llm import JsonObject, JsonValue

_Scalar = str | int | float | bool
_FactIndex = dict[str, tuple[_Scalar | None, tuple[str, ...]]]
_SCOPED_TOOLS = {"get_listing_metrics": "listing", "get_seller_metrics": "seller",
                 "get_market_comparison": "comparable_price_sample"}
_COMPARISON_FIELDS = ("listing_contact_rate_vs_reference", "listing_on_time_reply_rate_vs_reference")
_CONTINUOUS_FIELDS = {"contact_rate", "on_time_reply_rate", "sla_breach_rate",
                      "views_per_covered_listing_day", "price_deviation"}


def _rounding_match(field: str, observed: _Scalar | None, expected: _Scalar) -> bool:
    if (field.rsplit(".", 1)[-1] not in _CONTINUOUS_FIELDS
            or type(observed) not in (int, float) or type(expected) not in (int, float)):
        return False
    try:
        # Accept serialization noise in computed ratios, including values close to zero.
        return isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-15)
    except OverflowError:
        return False  # An arbitrarily large integer from the model cannot match a float metric.


def _rows(facts: JsonObject, key: str) -> Iterator[JsonObject]:
    rows = facts[key]
    assert isinstance(rows, list)
    for row in rows:
        assert isinstance(row, dict)
        yield row


def _scalar_fields(value: JsonObject, prefix: str) -> Iterator[tuple[str, _Scalar | None]]:
    for key, item in value.items():
        path = f"{prefix}.{key}"
        if isinstance(item, dict):
            yield from _scalar_fields(item, path)
        elif key != "entity" and (item is None or isinstance(item, (str, int, float, bool))):
            yield path, item


def _index_facts(facts: JsonObject) -> _FactIndex:
    index: _FactIndex = {}
    for row in _rows(facts, "evidence"):
        tool, call_id, payload = row["tool"], row["call_id"], row["payload"]
        assert isinstance(tool, str) and isinstance(call_id, str) and isinstance(payload, dict)
        if tool == "get_category_metrics":
            scopes = ((entity, payload[entity]) for entity in ("category", "segment"))
        elif tool in _SCOPED_TOOLS:
            scopes = iter(((_SCOPED_TOOLS[tool], payload),))
        else:
            continue
        for entity, scoped_payload in scopes:
            assert isinstance(scoped_payload, dict)
            index.update({field: (value, (call_id,)) for field, value in _scalar_fields(scoped_payload, entity)})

    for row in _rows(facts, "comparisons"):
        origins = row["evidence_call_ids"]
        assert isinstance(origins, list) and len(origins) == 2
        listing, reference = origins
        assert isinstance(listing, str) and isinstance(reference, str)
        for field in _COMPARISON_FIELDS:
            direction = row[field]
            assert isinstance(direction, str)
            index[f"comparison.{row['reference_entity']}.{field}"] = (direction, (listing, reference))
    return index


def _unavailable(value: _Scalar | None) -> bool:
    return value is None or value == "unavailable"


def checkable_fields(facts: JsonObject) -> list[JsonValue]:
    """Group available field paths by the original calls required to cite them."""
    by_origin: dict[tuple[str, ...], list[str]] = {}
    for field, (value, origins) in _index_facts(facts).items():
        if not _unavailable(value):
            by_origin.setdefault(origins, []).append(field)
    return [{"evidence_call_ids": list(origins), "fields": fields} for origins, fields in by_origin.items()]


def _check_fact(check: FactCheck, cited: set[str], facts: _FactIndex) -> FactCheckResult:
    if check.field not in facts:
        return FactCheckResult(check.field, DecisionStatus.INCONCLUSIVE, "fact_not_available")
    value, origins = facts[check.field]
    if not cited.issuperset(origins):
        return FactCheckResult(check.field, DecisionStatus.NOT_SUPPORTED, "missing_fact_citation", origins)
    if _unavailable(value):
        return FactCheckResult(check.field, DecisionStatus.INCONCLUSIVE, "value_unavailable", origins, value)
    if value == check.expected and isinstance(value, bool) == isinstance(check.expected, bool):
        return FactCheckResult(check.field, DecisionStatus.SUPPORTED, "matched", origins, value)
    if _rounding_match(check.field, value, check.expected):
        return FactCheckResult(check.field, DecisionStatus.SUPPORTED, "matched_with_tolerance", origins, value)
    return FactCheckResult(check.field, DecisionStatus.NOT_SUPPORTED, "contradicts_fact", origins, value)


def _review(proposal: EvidenceProposal, facts: _FactIndex) -> DecisionReview:
    cited = set(proposal.evidence_call_ids)
    checks = tuple(check if isinstance(check, RejectedFactCheck) else _check_fact(check, cited, facts)
                   for check in proposal.fact_checks)
    if any(check.status is DecisionStatus.NOT_SUPPORTED for check in checks):
        status = DecisionStatus.NOT_SUPPORTED
    elif checks and all(check.status is DecisionStatus.SUPPORTED for check in checks):
        status = DecisionStatus.SUPPORTED
    else:
        status = DecisionStatus.INCONCLUSIVE
    return DecisionReview(status, checks)


def review_decisions(facts: JsonObject, interpretation: InvestigationInterpretation | None) -> DecisionValidation:
    # A factual premise can be supported even when the statement or a proposed action needs human review.
    if interpretation is None:
        return DecisionValidation(DecisionStatus.INCONCLUSIVE, (), ())
    index = _index_facts(facts)
    return DecisionValidation(DecisionStatus.INCONCLUSIVE,
                              tuple(_review(item, index) for item in interpretation.hypotheses),
                              tuple(_review(item, index) for item in interpretation.recommendations))
