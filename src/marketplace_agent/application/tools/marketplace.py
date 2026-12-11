"""Authorized read tools bound to one immutable investigation scope."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import timedelta
from json import dumps
from typing import TypeVar, cast
from uuid import uuid4

from marketplace_agent.application.agent.contracts import ArgumentTypeMismatch, ArgumentValidation, InvestigationScope
from marketplace_agent.application.interfaces.investigation_reads import (
    CohortMetrics, ConversationExcerpt, ConversationPosition, InvestigationReader,
)
from marketplace_agent.application.interfaces.llm import JsonObject, ToolCall, ToolDefinition, ToolResult
from marketplace_agent.application.marketplace_queries import metrics_payload, price_benchmark_payload
from marketplace_agent.application.tools.history import HISTORY_GUIDANCE, HISTORY_TOOL
from marketplace_agent.domain.metrics import (
    MetricsWindow, calculate_listing_metrics, calculate_price_benchmark, utc_midnight,
)

_ReadValue = TypeVar("_ReadValue")
_CURSOR_LENGTH = 32
_PAGE_LIMIT_MIN, _PAGE_LIMIT_MAX = 1, 5
_PAGINATION = (
    "Both limit and cursor are optional. Omit cursor on the first page. The cursor is opaque. "
    "Only pass a next_cursor returned by this tool in the current investigation."
)
_SCOPED_ARGUMENTS = "Pass an empty JSON object: {}. This tool uses the scope already resolved by the application."
_JSON_TYPES = {
    dict: "object", list: "array", str: "string", bool: "boolean",
    int: "integer", float: "number", type(None): "null",
}


def _argument_type(value: object) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, str):
        return "string"
    return _JSON_TYPES.get(type(value), "other")


def json_text(value: object) -> str:
    return dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def json_size(value: object) -> int:
    return len(json_text(value).encode("utf-8"))


def error_result(call: ToolCall, code: str) -> ToolResult:
    return ToolResult(call.id, call.name, {"error": {"code": code}}, is_error=True)


def actionable_validation_feedback(tool: str, validation: ArgumentValidation) -> JsonObject:
    """Describe the accepted shape using validator metadata and fixed guidance."""
    pagination = tool == "get_conversations"
    feedback: JsonObject = {
        "category": validation.category,
        "allowed_arguments": ["limit", "cursor"] if pagination else [],
        "example_arguments": {},
        "correction": (f"Pass {{}} for the first page. If you set limit, use an integer from {_PAGE_LIMIT_MIN} to {_PAGE_LIMIT_MAX}."
                       if pagination else "Pass an empty JSON object: {}."),
    }
    if pagination:
        feedback["pagination"] = _PAGINATION
    return feedback


class ToolRegistry:
    """Advertise only reads available to the current investigation."""

    _summaries = {
        "get_listing": "Read scoped listing attributes and bounded title and description excerpts.",
        "get_listing_metrics": "Read scoped views, contacts, coverage, observed sales and SLA counts for the fixed window.",
        "get_market_comparison": "Read the asking-price median and sample for eligible peers in the fixed comparable segment.",
        "get_seller_metrics": "Read aggregate performance for the scoped seller, including the subject when eligible.",
        "get_category_metrics": "Read category and segment aggregates for the current and prior window, excluding the subject.",
    }

    def __init__(self, *, explicit_usage: bool = True, include_history: bool = False) -> None:
        summaries = self._summaries.copy()
        if include_history:
            summaries[HISTORY_TOOL] = (
                "Optionally read prior investigations for this listing and dataset. "
                "The eligible_history context field indicates availability (null means unknown). "
                "For example, use history to revisit a recurring gap or guide a current check. "
                f"{HISTORY_GUIDANCE}"
            )
        self._definitions = {
            name: ToolDefinition(name, f"{description} {_SCOPED_ARGUMENTS}" if explicit_usage else description, {
                "type": "object", "properties": {}, "additionalProperties": False,
            })
            for name, description in summaries.items()
        }
        paged_description = "Read a bounded page of conversation excerpts for the scoped listing and window."
        self._definitions["get_conversations"] = ToolDefinition(
            "get_conversations", f"{paged_description} {_PAGINATION}" if explicit_usage else paged_description,
            {"type": "object", "properties": {
                "cursor": {"type": "string", "minLength": _CURSOR_LENGTH, "maxLength": _CURSOR_LENGTH},
                "limit": {"type": "integer", "minimum": _PAGE_LIMIT_MIN, "maximum": _PAGE_LIMIT_MAX},
            }, "additionalProperties": False},
        )

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return deepcopy(tuple(self._definitions.values()))

    def allows(self, name: str) -> bool:
        return name in self._definitions


@dataclass(frozen=True, slots=True)
class PreparedTool:
    call_id: str
    name: str
    limit: int = 3
    after: ConversationPosition | None = None

    @property
    def cache_key(self) -> tuple[str, int, ConversationPosition | None]:
        return self.name, self.limit, self.after


@dataclass(frozen=True, slots=True)
class ToolRead:
    result: ToolResult
    page_positions: tuple[ConversationPosition, ...] = ()


def _window(window: MetricsWindow) -> JsonObject:
    return {"start": window.start.isoformat(), "end": window.end.isoformat(), "as_of": window.as_of.isoformat()}


def _cohort(metrics: CohortMetrics) -> JsonObject:
    return {**asdict(metrics), "contact_rate": metrics.contact_rate,
            "views_per_covered_listing_day": metrics.views_per_covered_listing_day}


def _period_deltas(current: JsonObject, prior: JsonObject) -> JsonObject:
    deltas: JsonObject = {}
    for cohort in ("category", "segment"):
        now, before = current[cohort], prior[cohort]
        if not isinstance(now, dict) or not isinstance(before, dict):
            deltas[cohort] = None
            continue
        delta: JsonObject = {}
        for metric in ("listing_count", "views_covered_listing_days", "expected_listing_days",
                       "observed_views", "views_per_covered_listing_day"):
            a, b = now[metric], before[metric]
            delta[metric] = a - b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        deltas[cohort] = delta
    return deltas


class ToolExecutor:
    """Validate arguments, enforce scope, and fit each read into its serialized envelope."""

    def __init__(
        self, reader: InvestigationReader, scope: InvestigationScope, registry: ToolRegistry,
        check_deadline: Callable[[], None], *, history: Callable[[], JsonObject] | None = None,
    ) -> None:
        self._reader = reader
        self._scope = scope
        self._registry = registry
        self._check_deadline = check_deadline
        self._history = history
        self._cursors: dict[str, ConversationPosition] = {}
        self._handlers: dict[str, Callable[[], JsonObject]] = {
            "get_listing": self._listing,
            "get_listing_metrics": self._metrics,
            "get_market_comparison": self._benchmark,
            "get_seller_metrics": self._seller,
            "get_category_metrics": self._category,
        }

    def _read(self, operation: Callable[[], _ReadValue]) -> _ReadValue:
        self._check_deadline()
        result = operation()
        self._check_deadline()
        return result

    def prepare(
        self, call: ToolCall, *, on_invalid: Callable[[ArgumentValidation], None] | None = None,
    ) -> PreparedTool | ToolResult:
        if not self._registry.allows(call.name) or (call.name == HISTORY_TOOL and self._history is None):
            return error_result(call, "unknown_tool")
        arguments = call.arguments
        if not isinstance(arguments, dict):
            if on_invalid is not None:
                on_invalid(ArgumentValidation("expected_object", _argument_type(arguments), None))
            return error_result(call, "invalid_arguments")

        if call.name == "get_conversations":
            return self._prepare_page(call, arguments, on_invalid)
        if arguments:
            if on_invalid is not None:
                on_invalid(ArgumentValidation("unexpected_properties", "object", len(arguments), len(arguments)))
            return error_result(call, "invalid_arguments")
        return PreparedTool(call.id, call.name)

    def _prepare_page(
        self, call: ToolCall, arguments: JsonObject, on_invalid: Callable[[ArgumentValidation], None] | None,
    ) -> PreparedTool | ToolResult:
        unexpected = len(arguments.keys() - {"cursor", "limit"})
        limit = arguments.get("limit", 3)
        cursor = arguments.get("cursor")
        cursor_present = "cursor" in arguments
        incompatible = []
        violations = []
        if type(limit) is not int:
            incompatible.append(ArgumentTypeMismatch("limit", "integer", _argument_type(limit)))
        elif not _PAGE_LIMIT_MIN <= limit <= _PAGE_LIMIT_MAX:
            violations.append("limit")
        if cursor_present:
            if not isinstance(cursor, str):
                incompatible.append(ArgumentTypeMismatch("cursor", "string", _argument_type(cursor)))
            elif len(cursor) != _CURSOR_LENGTH:
                violations.append("cursor")

        if unexpected or incompatible or violations:
            category = "unexpected_properties" if unexpected else "incompatible_type" if incompatible else "limit_violation"
            if on_invalid is not None:
                on_invalid(ArgumentValidation(
                    category, "object", len(arguments), unexpected,
                    incompatible_types=tuple(incompatible), limit_violations=tuple(violations),
                ))
            invalid_limit = any(issue.field == "limit" for issue in incompatible) or "limit" in violations
            return error_result(call, "invalid_arguments" if unexpected or invalid_limit else "invalid_cursor")

        if isinstance(cursor, str) and cursor not in self._cursors:
            if on_invalid is not None:
                on_invalid(ArgumentValidation("unrecognized_cursor", "object", len(arguments)))
            return error_result(call, "invalid_cursor")
        after = self._cursors[cursor] if isinstance(cursor, str) else None
        assert type(limit) is int
        return PreparedTool(call.id, call.name, limit, after)

    def execute(self, prepared: PreparedTool, byte_limit: int) -> ToolRead:
        if prepared.name == "get_conversations":
            return self._conversations(prepared, byte_limit)
        if prepared.name == HISTORY_TOOL:
            return self._previous_investigations(prepared, byte_limit)
        payload = self._handlers[prepared.name]()
        result = ToolResult(prepared.call_id, prepared.name, payload)
        if json_size(asdict(result)) <= byte_limit:
            return ToolRead(result)
        return ToolRead(self.oversized(prepared))

    def _previous_investigations(self, prepared: PreparedTool, byte_limit: int) -> ToolRead:
        assert self._history is not None
        result = ToolResult(prepared.call_id, prepared.name, self._read(self._history))
        items = result.payload["previous_investigations"]
        assert isinstance(items, list)
        if len(items) > 1 and json_size(asdict(result)) > byte_limit:
            items.pop()
            result.payload["has_more"] = True
        if items and json_size(asdict(result)) > byte_limit:
            # Keep complete statements with their references and validation status or omit them together.
            latest = items[0]
            assert isinstance(latest, dict)
            latest["details_truncated"] = True
            for key in ("recommendations", "hypotheses", "historical_facts"):
                rows = latest[key]
                assert isinstance(rows, list)
                while rows and json_size(asdict(result)) > byte_limit:
                    rows.pop()
        if json_size(asdict(result)) > byte_limit:
            return ToolRead(self.oversized(prepared))
        return ToolRead(result)

    @staticmethod
    def oversized(prepared: PreparedTool) -> ToolResult:
        return ToolResult(prepared.call_id, prepared.name, {"error": {"code": "result_too_large"}}, True)

    def _listing(self) -> JsonObject:
        listing = self._scope.listing
        return {**asdict(listing), "published_at": listing.published_at.isoformat(), "currency": "BRL",
                "title": listing.title[:160], "title_truncated": len(listing.title) > 160,
                "description": listing.description[:480] if listing.description else listing.description,
                "description_truncated": len(listing.description or "") > 480}

    def _metrics(self) -> JsonObject:
        scope = self._scope
        listing_id = scope.listing.id
        metrics = calculate_listing_metrics(
            scope.listing, scope.window, self._read(lambda: self._reader.metric_days(listing_id, scope.window)),
            self._read(lambda: self._reader.conversations(listing_id, scope.window)), scope.response_hours,
        )
        return cast(JsonObject, metrics_payload(metrics))

    def _benchmark(self) -> JsonObject:
        scope = self._scope
        cutoff = scope.window.as_of
        benchmark = calculate_price_benchmark(
            scope.listing, self._read(lambda: self._reader.comparable_prices(scope.listing, cutoff)),
            scope.minimum_sample, cutoff,
        )
        return {**cast(JsonObject, price_benchmark_payload(benchmark)), "minimum_sample": scope.minimum_sample,
                "subject_price_cents": scope.listing.price_cents, "currency": "BRL"}

    def _seller(self) -> JsonObject:
        scope = self._scope
        metrics = self._read(lambda: self._reader.cohort_metrics(
            scope.listing, scope.window, scope.response_hours, "seller",
        ))
        others = metrics.listing_count - int(metrics.subject_included)
        return {"seller_id": scope.listing.seller_id, **_cohort(metrics),
                "other_listing_count": others, "has_other_listings": others > 0}

    def _category(self) -> JsonObject:
        scope = self._scope
        current = scope.window
        prior = MetricsWindow(current.start - (current.end - current.start), current.start, utc_midnight(current.start))
        listing = scope.listing
        current_period, prior_period = self._period(current), self._period(prior)
        return {"category_id": listing.category_id, "excluded_listing_id": listing.id,
                "segment": {"product_family_id": listing.product_family_id, "condition": listing.condition,
                            "region": listing.region},
                "current": current_period, "prior": prior_period,
                "current_minus_prior": _period_deltas(current_period, prior_period)}

    def _period(self, window: MetricsWindow) -> JsonObject:
        scope = self._scope
        history_days = max(0, (window.end - max(window.start, scope.history_start)).days)
        data: JsonObject = {"window": _window(window), "days_in_dataset_history": history_days,
                            "history_status": "unavailable" if not history_days else
                            "partial" if window.start < scope.history_start else "within_history",
                            "category": None, "segment": None}
        if history_days:
            for cohort in ("category", "segment"):
                data[cohort] = _cohort(self._read(lambda: self._reader.cohort_metrics(
                    scope.listing, window, scope.response_hours, cohort,
                )))
        return data

    @staticmethod
    def _excerpt(row: ConversationExcerpt, body_limit: int) -> JsonObject:
        return {"id": row.position.id, "started_at": row.position.started_at.isoformat(),
                "messages_truncated": row.messages_truncated,
                "messages": [{"sender_role": m.sender_role, "sent_at": m.sent_at.isoformat(),
                              "body": m.body[:body_limit], "body_truncated": m.body_truncated or len(m.body) > body_limit}
                             for m in row.messages]}

    def _conversations(self, prepared: PreparedTool, byte_limit: int) -> ToolRead:
        scope = self._scope
        rows = self._read(lambda: self._reader.conversation_page(
            scope.listing.id, scope.window, prepared.after, prepared.limit + 1,
        ))
        token = uuid4().hex

        def render(count: int, body_limit: int) -> ToolResult:
            more = count < len(rows)
            return ToolResult(prepared.call_id, prepared.name, {
                "conversations": [self._excerpt(row, body_limit) for row in rows[:count]],
                "has_more": more, "next_cursor": token if more else None,
                "page_truncated": count < min(len(rows), prepared.limit),
            })

        count = min(len(rows), prepared.limit)
        result = render(count, 240)
        while count > 1 and json_size(asdict(result)) > byte_limit:
            count -= 1
            result = render(count, 240)
        if count == 1 and json_size(asdict(result)) > byte_limit:
            for body_limit in (120, 60, 30, 0):
                result = render(count, body_limit)
                if json_size(asdict(result)) <= byte_limit:
                    break
        if json_size(asdict(result)) > byte_limit:
            return ToolRead(self.oversized(prepared))
        if count and result.payload["has_more"]:
            self._cursors[token] = rows[count - 1].position
        return ToolRead(result, tuple(row.position for row in rows[:count]))
