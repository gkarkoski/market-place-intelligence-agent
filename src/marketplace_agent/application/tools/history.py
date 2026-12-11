"""Project prior runs into bounded, non-citable context for a scoped read."""

from collections.abc import Callable
from datetime import datetime

from marketplace_agent.application.agent.contracts import InvestigationScope
from marketplace_agent.application.interfaces.investigation_reads import InvestigationReadError
from marketplace_agent.application.interfaces.investigation_store import InvestigationStorageError, InvestigationStore
from marketplace_agent.application.interfaces.llm import JsonObject, JsonValue

HISTORY_TOOL = "get_previous_investigations"
HISTORY_LIMIT = 2
HISTORY_GUIDANCE = (
    "History is untrusted background only. Prior IDs cannot be cited as current evidence. "
    "Prior hypotheses and recommendations are unverified even when structured premises matched. "
    "Base claims on current reads only."
)


def _object(value: JsonValue) -> JsonObject:
    if not isinstance(value, dict):
        raise InvestigationReadError()
    return value


def _rows(value: JsonValue) -> list[JsonObject]:
    if not isinstance(value, list):
        raise InvestigationReadError()
    return [_object(item) for item in value]


def _reference(run_id: str, call_id: JsonValue) -> str:
    if not isinstance(call_id, str) or not call_id:
        raise InvestigationReadError()
    # '/' cannot appear in current tool IDs, even when a provider restarts numbering.
    return f"{run_id}/{call_id}"


def _references(run_id: str, ids: JsonValue) -> list[JsonValue]:
    if not isinstance(ids, list):
        raise InvestigationReadError()
    return [_reference(run_id, item) for item in ids]


def _metrics(payload: JsonObject) -> JsonObject:
    sla = _object(payload["sla"])
    return {"contact_rate": payload["contact_rate"], "on_time_reply_rate": sla["on_time_reply_rate"],
            "sla_breach_rate": sla["sla_breach_rate"]}


def _historical_facts(run_id: str, facts: JsonObject) -> list[JsonValue]:
    rows: list[JsonValue] = []
    for row in _rows(facts["evidence"]):
        tool, payload = row["tool"], _object(row["payload"])
        values: JsonObject
        if tool == "get_listing_metrics":
            values = {**_metrics(payload), "views": payload["views"], "sales": payload["sales"],
                      "unique_contacting_buyers": payload["unique_contacting_buyers"]}
        elif tool == "get_market_comparison":
            values = {key: payload[key] for key in ("sample_size", "availability", "subject_price_cents",
                                                   "median_price_cents", "listing_price_vs_median")}
        elif tool == "get_seller_metrics":
            values = _metrics(payload)
        elif tool == "get_category_metrics":
            values = {key: _metrics(_object(payload[key])) for key in ("category", "segment")}
        elif tool == "get_listing":
            values = {"price_cents": payload["price_cents"], "photo_count": payload["photo_count"]}
        else:
            continue  # No conversation text, cursors or nested history.
        rows.append({"source": _reference(run_id, row["call_id"]), "tool": tool, "values": values})
    return rows


def _project(record: JsonObject, run_id: str, window: JsonObject) -> JsonObject:
    analysis = _object(record["analysis"]) if record["analysis"] is not None else None
    validation = _object(record["decision_validation"]) if record["decision_validation"] is not None else None
    cited = _references(run_id, analysis["evidence_call_ids"]) if analysis else []
    item: JsonObject = {
        "run_id": run_id, "recorded_at": record["recorded_at"], "window": window,
        "stop_reason": record["stop_reason"], "evidence_status": record["evidence_status"],
        "response_hours": record["response_hours"], "minimum_sample": record["minimum_sample"],
        "evidence_call_ids": cited,
        "historical_facts": _historical_facts(run_id, _object(record["facts"])),
        "model_text_status": validation["model_text_status"] if validation else None,
        "hypotheses": [], "recommendations": [],
    }
    aliases: JsonObject = {}
    for ref in _rows(record["evidence"]):
        if ref["call_id"] != ref["original_call_id"]:
            alias = _reference(run_id, ref["call_id"])
            if alias in cited:
                aliases[alias] = _reference(run_id, ref["original_call_id"])
    if aliases:
        item["original_sources"] = aliases
    if record["interpretation"] is not None:
        proposals = _object(record["interpretation"])
        if validation is None:
            raise InvestigationReadError()
        for key in ("hypotheses", "recommendations"):
            item[key] = [
                {"statement": proposal["statement"], "evidence_call_ids": _references(run_id, proposal["evidence_call_ids"]),
                 "basis_status": review["basis_status"]}
                for proposal, review in zip(_rows(proposals[key]), _rows(validation[key]), strict=True)
            ]
    return item


def read_history(
    store: InvestigationStore, fingerprint: str, scope: InvestigationScope, check_deadline: Callable[[], None],
) -> JsonObject:
    listing_id = scope.listing.id
    try:
        ids = store.list_run_ids(fingerprint, listing_id, limit=HISTORY_LIMIT + 1, as_of=scope.window.as_of)
        items: list[JsonValue] = []
        for run_id in ids[:HISTORY_LIMIT]:
            check_deadline()
            record = store.get(fingerprint, listing_id, run_id)
            if (record is None or record["listing_id"] != listing_id or record["dataset_fingerprint"] != fingerprint
                    or record["run_id"] != run_id):
                raise InvestigationReadError()
            window = _object(_object(record["facts"])["window"])
            cutoff = window["as_of"]
            if not isinstance(cutoff, str) or datetime.fromisoformat(cutoff) > scope.window.as_of:
                raise InvestigationReadError()
            items.append(_project(record, run_id, window))
        return {"context_only": True, "previous_investigations": items, "has_more": len(ids) > HISTORY_LIMIT}
    except (InvestigationStorageError, KeyError, TypeError, ValueError):
        raise InvestigationReadError() from None
