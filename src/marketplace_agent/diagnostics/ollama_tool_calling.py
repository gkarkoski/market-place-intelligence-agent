"""Run bounded experiments on the Phase 3 synthetic investigation contract."""

import argparse
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from json import dumps
from pathlib import Path
from re import fullmatch
from time import perf_counter

from marketplace_agent.application.agent.contracts import (
    PRELIMINARY_ANALYSIS_SCHEMA, InvestigationBudget, InvestigationRequest,
)
from marketplace_agent.application.agent.service import (
    AUTHORIZED_SCOPE_INSTRUCTION, BASE_INVESTIGATION_INSTRUCTION, InvestigationService,
)
from marketplace_agent.application.interfaces.investigation_reads import InvestigationReader
from marketplace_agent.application.interfaces.llm import JsonObject, LlmProvider, LlmRequest, LlmResponse
from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.application.marketplace_queries import default_window
from marketplace_agent.application.tools.marketplace import ToolRegistry, actionable_validation_feedback
from marketplace_agent.diagnostics._tool_calling_report import summarize_arm, summarize_run
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply, LocalHttp, loopback_address
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider
from marketplace_agent.infrastructure.persistence.investigation_reads import SQLiteInvestigationReader
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace, dataset_fingerprint
from marketplace_agent.infrastructure.persistence.sqlite import connect
from marketplace_agent.infrastructure.synthetic.marketplace import SYNTHETIC_BASELINE_FINGERPRINT as _FINGERPRINT

_MODEL = "qwen2.5:7b"
_ENDPOINT = "http://127.0.0.1:11434"
_CONTEXT = 4096
_REPETITIONS = 3
_DB = Path("data/marketplace.sqlite3")
_LISTING = "038d4d5ec7475cf6979005a6438108d3"
_BUDGET = InvestigationBudget(llm_calls=8, tool_calls=12, deadline_seconds=120.0, timeout_seconds=20.0,
                              max_output_tokens=1024, result_bytes=4096, context_bytes=32768)
_CONVERSATIONS = "get_conversations"
_CONTROLLED_REPLY = HttpReply(200, dumps({
    "done": True, "done_reason": "stop", "message": {"role": "assistant", "content": "", "tool_calls": [{
        "function": {"name": _CONVERSATIONS, "arguments": {"fixture_extra": True, "cursor": "fixture-invalid"}},
    }]},
}).encode())


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    temperature: int | None = None
    explicit_scope: bool = False
    tool_descriptions: bool = False
    actionable_feedback: bool = False
    controlled_error: bool = False


_EXPERIMENTS = {
    "A": (Arm("A"),),
    "B": (Arm("B", temperature=0),),
    "C": (Arm("C", explicit_scope=True),),
    "D": (Arm("D", tool_descriptions=True),),
    "E": (Arm("E-current", controlled_error=True), Arm("E-actionable", actionable_feedback=True, controlled_error=True)),
    "F": (Arm("F", temperature=0, explicit_scope=True, tool_descriptions=True, actionable_feedback=True),),
}
_ALLOWED_ARGUMENTS = {
    definition.name: frozenset(definition.parameters["properties"])
    for definition in ToolRegistry().definitions
}


HttpExchange = Callable[[str, str, JsonObject | None, float], HttpReply]


class _ExperimentExchange:
    def __init__(self, exchange: HttpExchange, arm: Arm) -> None:
        self.exchange = exchange
        self.arm = arm
        self.requests: Counter[str] = Counter()
        self.injected_turns = 0

    def __call__(self, method: str, path: str, payload: JsonObject | None, deadline: float) -> HttpReply:
        if path == "/api/chat" and payload is not None:
            if self.arm.controlled_error and not self.injected_turns:
                self.injected_turns = 1
                return _CONTROLLED_REPLY
        self.requests[path] += 1
        return self.exchange(method, path, payload, deadline)


class _NameInspection:
    """Collect only bounded names from known tools. The report filters by actual rejection."""

    def __init__(self, provider: LlmProvider) -> None:
        self.provider = provider
        self.names: dict[str, list[str]] = {}

    def generate(self, request: LlmRequest) -> LlmResponse:
        response = self.provider.generate(request)
        for call in response.tool_calls:
            if len(self.names) >= _BUDGET.tool_calls:
                break
            allowed = _ALLOWED_ARGUMENTS.get(call.name)
            if allowed is None or not isinstance(call.arguments, dict):
                continue
            names = sorted(key for key in call.arguments if key not in allowed and _safe_name(key))[:4]
            if names:
                self.names[call.id] = names
        return response

    def close(self) -> None:
        self.provider.close()


def _safe_name(name: str) -> bool:
    return bool(fullmatch(r"[a-z][a-z0-9_]{0,31}", name)) and not (
        any(part in name for part in ("secret", "token", "password", "credential", "api_key"))
        or fullmatch(r"[a-f0-9]{16,}", name)
    )


def _run_case(
    arm: Arm, reader: InvestigationReader, request: InvestigationRequest, exchange: HttpExchange, *,
    inspect_names: bool = False, clock: Callable[[], float] = perf_counter,
) -> dict:
    transport = _ExperimentExchange(exchange, arm)
    inspection = None

    def provider() -> LlmProvider:
        nonlocal inspection
        adapter = OllamaProvider(_MODEL, base_url=_ENDPOINT, context_tokens=_CONTEXT,
                                 temperature=arm.temperature, final_schema=PRELIMINARY_ANALYSIS_SCHEMA,
                                 transport=transport, clock=clock)
        if inspect_names:
            inspection = _NameInspection(adapter)
            return inspection
        return adapter

    instruction = BASE_INVESTIGATION_INSTRUCTION
    if arm.explicit_scope:
        instruction = f"{instruction} {AUTHORIZED_SCOPE_INSTRUCTION}"
    service = InvestigationService(
        reader, provider, provider="ollama", model=_MODEL, clock=clock,
        registry=ToolRegistry(explicit_usage=arm.tool_descriptions), system_instruction=instruction,
        validation_feedback=actionable_validation_feedback if arm.actionable_feedback else None,
    )
    result = service.investigate(request)
    names = (inspection.names if inspection is not None else {}) if inspect_names else None
    report = summarize_run(result, names,
                           controlled_tool=_CONVERSATIONS if transport.injected_turns else None)
    report["http_requests"] = {
        "chat": transport.requests["/api/chat"],
        "metadata": sum(transport.requests.values()) - transport.requests["/api/chat"],
        "synthetic_turns": transport.injected_turns,
    }
    return report


def _verified_request() -> InvestigationRequest:
    with connect(_DB, timeout=0.25) as connection:
        connection.execute("PRAGMA query_only = ON")
        receipt = SQLiteMarketplace(connection).dataset_receipt()
        if receipt.fingerprint != _FINGERPRINT or dataset_fingerprint(connection, receipt.identity) != _FINGERPRINT:
            raise DatasetConflict("The experiment requires the original synthetic Phase 2 snapshot.")
    return InvestigationRequest(_LISTING, default_window(receipt.identity.reference_date), budget=_BUDGET)


def _run_experiments(selection: str, *, inspect_names: bool) -> dict:
    request = _verified_request()
    exchange = LocalHttp(loopback_address(_ENDPOINT))
    arms = tuple(arm for group in _EXPERIMENTS.values() for arm in group) if selection == "all" else _EXPERIMENTS[selection]
    runs: dict[str, list[dict]] = {arm.name: [] for arm in arms}
    for repetition in range(1, _REPETITIONS + 1):
        for arm in arms:
            expires = perf_counter() + _BUDGET.deadline_seconds
            with connect(_DB, timeout=0.25) as connection:
                connection.execute("PRAGMA query_only = ON")
                connection.set_progress_handler(lambda: int(perf_counter() >= expires), 1000)
                result = _run_case(arm, SQLiteInvestigationReader(connection), request, exchange,
                                   inspect_names=inspect_names)
            runs[arm.name].append({"repetition": repetition, **result})
    return {
        "provider": "ollama", "model": _MODEL, "context_tokens": _CONTEXT, "thinking": "auto",
        "budget": asdict(_BUDGET), "seed_policy": "omitted_in_all_arms", "repetitions_per_arm": _REPETITIONS,
        "snapshot_fingerprint": _FINGERPRINT, "listing_id": request.listing_id,
        "arms": [{"settings": asdict(arm), "summary": summarize_arm(runs[arm.name]), "runs": runs[arm.name]}
                 for arm in arms],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the bounded synthetic Ollama tool-calling experiments.")
    parser.add_argument("--experiment", required=True, choices=(*_EXPERIMENTS, "all"))
    parser.add_argument("--live", action="store_true", required=True, help="Permit inference on the loopback daemon.")
    parser.add_argument("--inspect-argument-names", action="store_true",
                        help="Include bounded, sanitized unexpected argument names for rejected synthetic calls.")
    args = parser.parse_args(argv)
    try:
        report = _run_experiments(args.experiment, inspect_names=args.inspect_argument_names)
    except (DatasetConflict, OSError, sqlite3.Error):
        print("Experiment failed (original synthetic snapshot unavailable).", file=sys.stderr)
        return 1
    print(dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
