"""Request, result, budget and trace contracts for a single investigation."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from re import fullmatch

from marketplace_agent.application.interfaces.llm import JsonObject, ProviderDiagnostic, TokenUsage
from marketplace_agent.domain.follow_up import FOLLOW_UP_REASON_MAX_LENGTH, FollowUpRequest
from marketplace_agent.domain.human_review import HumanReviewRequest, REVIEW_REASON_MAX_LENGTH
from marketplace_agent.domain.marketplace import Listing
from marketplace_agent.domain.metrics import DEFAULT_MIN_COMPARABLES, DEFAULT_RESPONSE_HOURS, MetricsWindow

MAX_INVESTIGATION_OUTPUT_TOKENS = 32768
MAX_INVESTIGATION_SECONDS = 3600
INTEGER_BUDGET_LIMITS = {
    "llm_calls": (1, 100), "tool_calls": (0, 1000), "max_output_tokens": (1, MAX_INVESTIGATION_OUTPUT_TOKENS),
    "result_bytes": (256, 262144), "context_bytes": (256, 1048576),
}
TIME_BUDGET_FIELDS = ("deadline_seconds", "timeout_seconds")


class InvalidInvestigationBudget(ValueError):
    """A configuration failure with a public parameter name and numeric bounds."""


class StopReason(StrEnum):
    COMPLETED = "completed"
    INVALID_REQUEST = "invalid_request"
    LISTING_UNAVAILABLE = "listing_unavailable"
    READ_FAILED = "read_failed"
    DEADLINE = "deadline"
    LLM_BUDGET = "llm_budget"
    TOOL_BUDGET = "tool_budget"
    CONTEXT_BUDGET = "context_budget"
    NO_PROGRESS = "no_progress"
    PROVIDER_ERROR = "provider_error"
    PROVIDER_LIMIT = "provider_limit"
    PROVIDER_BLOCKED = "provider_blocked"
    INVALID_PROTOCOL = "invalid_protocol"
    INVALID_FINAL = "invalid_final"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class InvestigationBudget:
    llm_calls: int = 8
    tool_calls: int = 12
    deadline_seconds: float = 120.0
    timeout_seconds: float = 20.0
    max_output_tokens: int = 1024
    result_bytes: int = 4096
    context_bytes: int = 32768

    def __post_init__(self) -> None:
        for name, (minimum, maximum) in INTEGER_BUDGET_LIMITS.items():
            value = getattr(self, name)
            if type(value) is not int:
                raise InvalidInvestigationBudget(f"{name} must be an integer in [{minimum}, {maximum}].")
            if not minimum <= value <= maximum:
                raise InvalidInvestigationBudget(f"{name}={value} is outside [{minimum}, {maximum}].")
        for name in TIME_BUDGET_FIELDS:
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise InvalidInvestigationBudget(f"{name} must be numeric in (0, {MAX_INVESTIGATION_SECONDS}].")
            if not 0 < value <= MAX_INVESTIGATION_SECONDS:
                raise InvalidInvestigationBudget(f"{name}={value} is outside (0, {MAX_INVESTIGATION_SECONDS}].")


@dataclass(frozen=True, slots=True)
class InvestigationRequest:
    listing_id: str
    window: MetricsWindow | None = None
    response_hours: int = DEFAULT_RESPONSE_HOURS
    minimum_sample: int = DEFAULT_MIN_COMPARABLES
    objective: str = "Investigate possible conversion bottlenecks for this listing."
    budget: InvestigationBudget = field(default_factory=InvestigationBudget)

    def __post_init__(self) -> None:
        if not isinstance(self.listing_id, str) or not fullmatch(r"[A-Za-z0-9_-]{1,80}", self.listing_id):
            raise ValueError("Invalid listing ID.")
        if not isinstance(self.objective, str) or not self.objective.strip() or len(self.objective) > 512:
            raise ValueError("Invalid investigation objective.")
        self.objective.encode("utf-8")
        if type(self.response_hours) is not int or not 1 <= self.response_hours <= 1344:
            raise ValueError("Invalid response SLA.")
        if type(self.minimum_sample) is not int or not 1 <= self.minimum_sample <= 1000:
            raise ValueError("Invalid comparable sample minimum.")
        if self.window is not None:
            duration = self.window.end - self.window.start
            if self.window.start.toordinal() <= duration.days:
                raise ValueError("The prior window would precede the earliest supported date.")


@dataclass(frozen=True, slots=True)
class InvestigationScope:
    listing: Listing = field(repr=False)
    window: MetricsWindow
    history_start: date
    response_hours: int
    minimum_sample: int


@dataclass(frozen=True, slots=True)
class PreliminaryAnalysis:
    summary: str
    evidence_call_ids: tuple[str, ...]
    uncertainties: tuple[str, ...]


ANALYSIS_SUMMARY_MAX_LENGTH = 1500
ANALYSIS_UNCERTAINTY_MAX_LENGTH = 300
ANALYSIS_UNCERTAINTIES_MAX_COUNT = 8
_ANALYSIS_PROPERTIES: JsonObject = {
    "summary": {"type": "string", "minLength": 1, "maxLength": ANALYSIS_SUMMARY_MAX_LENGTH},
    "evidence_call_ids": {"type": "array", "items": {"type": "string"}},
    "uncertainties": {
        "type": "array", "maxItems": ANALYSIS_UNCERTAINTIES_MAX_COUNT,
        "items": {"type": "string", "minLength": 1, "maxLength": ANALYSIS_UNCERTAINTY_MAX_LENGTH},
    },
}
PRELIMINARY_ANALYSIS_SCHEMA: JsonObject = {
    "type": "object",
    "additionalProperties": False,
    "required": list(_ANALYSIS_PROPERTIES),
    "properties": _ANALYSIS_PROPERTIES,
}


class DecisionStatus(StrEnum):
    SUPPORTED = "supported"
    NOT_SUPPORTED = "not_supported"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class FactCheck:
    field: str
    expected: str | int | float | bool


@dataclass(frozen=True, slots=True)
class RejectedFactCheck:
    code: str
    field_path: str
    status: DecisionStatus = field(default=DecisionStatus.NOT_SUPPORTED, init=False)


@dataclass(frozen=True, slots=True)
class EvidenceProposal:
    statement: str
    evidence_call_ids: tuple[str, ...]
    fact_checks: tuple[FactCheck | RejectedFactCheck, ...] = ()


@dataclass(frozen=True, slots=True)
class InvestigationInterpretation:
    hypotheses: tuple[EvidenceProposal, ...]
    recommendations: tuple[EvidenceProposal, ...]


@dataclass(frozen=True, slots=True)
class FactCheckResult:
    field: str
    status: DecisionStatus
    reason: str
    evidence_call_ids: tuple[str, ...] = ()
    observed: str | int | float | bool | None = None


@dataclass(frozen=True, slots=True)
class DecisionReview:
    basis_status: DecisionStatus
    checks: tuple[FactCheckResult | RejectedFactCheck, ...]


@dataclass(frozen=True, slots=True)
class DecisionValidation:
    model_text_status: DecisionStatus
    hypotheses: tuple[DecisionReview, ...]
    recommendations: tuple[DecisionReview, ...]


PROPOSAL_MAX_COUNT = 3
PROPOSAL_MAX_LENGTH = 300
FACT_CHECK_MAX_COUNT = 3
FACT_CHECK_FIELD_MAX_LENGTH = 96
FACT_CHECK_VALUE_MAX_LENGTH = 64
_PROPOSALS_SCHEMA: JsonObject = {
    "type": "array", "maxItems": PROPOSAL_MAX_COUNT,
    "items": {
        "type": "object", "additionalProperties": False, "required": ["statement", "evidence_call_ids", "fact_checks"],
        "properties": {
            "statement": {"type": "string", "minLength": 1, "maxLength": PROPOSAL_MAX_LENGTH},
            "evidence_call_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            "fact_checks": {
                "type": "array", "maxItems": FACT_CHECK_MAX_COUNT,
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["field", "expected"],
                    "properties": {
                        "field": {"type": "string", "minLength": 1, "maxLength": FACT_CHECK_FIELD_MAX_LENGTH},
                        "expected": {"anyOf": [{"type": "number"}, {"type": "boolean"},
                                               {"type": "string", "minLength": 1, "maxLength": FACT_CHECK_VALUE_MAX_LENGTH}]},
                    },
                },
            },
        },
    },
}
DEDICATED_SYNTHESIS_SCHEMA: JsonObject = {
    **PRELIMINARY_ANALYSIS_SCHEMA,
    "required": [*_ANALYSIS_PROPERTIES, "hypotheses", "recommendations"],
    "properties": {**_ANALYSIS_PROPERTIES, "hypotheses": _PROPOSALS_SCHEMA, "recommendations": _PROPOSALS_SCHEMA},
}


def with_review_request(schema: JsonObject) -> JsonObject:
    """Extend the final response schema for runs with durable internal actions."""
    properties = schema["properties"]
    assert isinstance(properties, dict)
    return {**schema, "properties": {**properties, "review_request": {"anyOf": [
        {"type": "null"},
        {
            "type": "object", "additionalProperties": False, "required": ["reason", "evidence_call_ids"],
            "properties": {
                "reason": {"type": "string", "minLength": 1, "maxLength": REVIEW_REASON_MAX_LENGTH},
                "evidence_call_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    ]}}}


def with_follow_up_request(schema: JsonObject) -> JsonObject:
    properties = schema["properties"]
    assert isinstance(properties, dict)
    follow_up: JsonObject = {
        "type": "object",
        "additionalProperties": False,
        "required": ["reason", "evidence_call_ids", "due_date"],
        "properties": {
            "reason": {"type": "string", "minLength": 1, "maxLength": FOLLOW_UP_REASON_MAX_LENGTH},
            "evidence_call_ids": {"type": "array", "items": {"type": "string"}},
            "due_date": {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
        },
    }
    return {**schema, "properties": {**properties, "follow_up_request": {"anyOf": [{"type": "null"}, follow_up]}}}


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    call_id: str
    tool: str
    original_call_id: str
    excerpt: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class ArgumentTypeMismatch:
    field: str
    expected_type: str
    received_type: str


@dataclass(frozen=True, slots=True)
class ArgumentValidation:
    category: str
    arguments_type: str
    property_count: int | None
    unexpected_property_count: int = 0
    missing_required_fields: tuple[str, ...] = ()
    incompatible_types: tuple[ArgumentTypeMismatch, ...] = ()
    limit_violations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TraceEvent:
    stage: str
    outcome: str
    elapsed_ms: float
    duration_ms: float | None = None
    tool: str | None = None
    call_id: str | None = None
    original_call_id: str | None = None
    code: str | None = None
    count: int | None = None
    usage: TokenUsage | None = None
    argument_validation: ArgumentValidation | None = None
    provider_diagnostic: ProviderDiagnostic | None = None
    field_path: str | None = None
    assessment_gap: str | None = None


@dataclass(frozen=True, slots=True)
class RunCounters:
    llm_calls: int
    tools_requested: int
    tools_admitted: int
    tools_executed: int
    tools_rejected: int
    tools_reused: int
    context_bytes_sent: int


@dataclass(frozen=True, slots=True)
class UsageMeasure:
    status: str
    reported_sum: int | None
    reported_turns: int


@dataclass(frozen=True, slots=True)
class InvestigationResult:
    run_id: str
    listing_id: str
    provider: str
    model: str | None
    stop_reason: StopReason
    elapsed_ms: float
    analysis: PreliminaryAnalysis | None
    evidence_status: str
    evidence: tuple[EvidenceRef, ...]
    counters: RunCounters
    usage: dict[str, UsageMeasure]
    trace: tuple[TraceEvent, ...]
    error_code: str | None = None
    retryable: bool | None = None
    retry_after_seconds: float | None = None
    facts: JsonObject = field(default_factory=dict)
    interpretation: InvestigationInterpretation | None = None
    decision_validation: DecisionValidation | None = None
    review_request: HumanReviewRequest | None = None
    follow_up_request: FollowUpRequest | None = None
