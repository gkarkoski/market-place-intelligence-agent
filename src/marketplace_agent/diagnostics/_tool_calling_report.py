"""Compute sanitized measures from an investigation without exporting its content."""

from collections import Counter, defaultdict
from dataclasses import asdict

from marketplace_agent.application.agent.contracts import InvestigationResult


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _recovery(counts: Counter[str]) -> dict:
    return {**{key: counts[key] for key in ("rejection_rounds", "followup_attempts", "corrected", "with_evidence")},
            "rate": _rate(counts["corrected"], counts["followup_attempts"])}


def summarize_run(
    result: InvestigationResult, inspected_names: dict[str, list[str]] | None = None, *,
    controlled_tool: str | None = None,
) -> dict:
    rejected: set[tuple[int, str]] = set()
    valid: dict[tuple[int, str], set[str]] = defaultdict(set)
    categories: Counter[str] = Counter()
    names = []
    turn = invalid = 0
    for event in result.trace:
        if event.stage == "llm" and event.outcome == "requested":
            turn += 1
        elif event.stage == "batch" and event.outcome == "rejected":
            categories[event.code or "batch_rejected"] += event.count or 0
        elif event.stage == "tool" and event.tool is not None:
            if event.outcome == "rejected":
                diagnosis = event.argument_validation
                categories[diagnosis.category if diagnosis else event.code or "tool_rejected"] += 1
                if diagnosis is not None:
                    invalid += 1
                    rejected.add((turn, event.tool))
                    if inspected_names is not None and event.call_id in inspected_names:
                        names.append({"call_id": event.call_id, "tool": event.tool,
                                      "names": inspected_names[event.call_id]})
            elif event.outcome in {"executed", "reused", "interrupted"} and event.call_id is not None:
                valid[turn, event.tool].add(event.call_id)

    evidence_ids = {reference.call_id for reference in result.evidence}
    evidence_origins = {reference.original_call_id for reference in result.evidence}
    recovery: Counter[str] = Counter()
    controlled: Counter[str] = Counter()
    for rejected_turn, tool in rejected:
        after = valid.get((rejected_turn + 1, tool), set())
        outcomes = {"rejection_rounds": 1, "followup_attempts": int(rejected_turn < turn),
                    "corrected": int(bool(after)), "with_evidence": int(not evidence_ids.isdisjoint(after))}
        recovery.update(outcomes)
        if rejected_turn == 1 and tool == controlled_tool:
            controlled.update(outcomes)

    counts = result.counters
    valid_count = counts.tools_executed + counts.tools_reused
    report = {
        "run_id": result.run_id, "stop_reason": result.stop_reason.value, "elapsed_ms": result.elapsed_ms,
        "error_code": result.error_code, "counters": asdict(counts),
        "argument_validity": {"valid": valid_count, "invalid": invalid,
                              "rate": _rate(valid_count, valid_count + invalid)},
        "evidence_collection": {"successful_origins": len(evidence_origins), "has_evidence": bool(evidence_origins),
                                "rate_per_execution": _rate(len(evidence_origins), counts.tools_executed)},
        "recovery": _recovery(recovery), "rejection_categories": dict(sorted(categories.items())),
        "usage": {key: asdict(result.usage[key]) for key in ("input_tokens", "output_tokens")},
    }
    if controlled_tool is not None:
        report["controlled_recovery"] = _recovery(controlled)
    if inspected_names is not None:
        report["unexpected_argument_names"] = names
    return report


def summarize_arm(runs: list[dict]) -> dict:
    counters: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    recovery: Counter[str] = Counter()
    controlled: Counter[str] = Counter()
    http_requests: Counter[str] = Counter()
    for run in runs:
        counters.update(run["counters"])
        stop_reasons[run["stop_reason"]] += 1
        categories.update(run["rejection_categories"])
        recovery.update({key: value for key, value in run["recovery"].items() if key != "rate"})
        controlled.update({key: value for key, value in run.get("controlled_recovery", {}).items() if key != "rate"})
        http_requests.update(run["http_requests"])
    valid = sum(run["argument_validity"]["valid"] for run in runs)
    invalid = sum(run["argument_validity"]["invalid"] for run in runs)
    origins = sum(run["evidence_collection"]["successful_origins"] for run in runs)
    with_evidence = sum(run["evidence_collection"]["has_evidence"] for run in runs)
    usage = {}
    for key in ("input_tokens", "output_tokens"):
        reported = [run["usage"][key] for run in runs if run["usage"][key]["reported_sum"] is not None]
        usage[key] = {
            "reported_sum": sum(item["reported_sum"] for item in reported) if reported else None,
            "reported_turns": sum(item["reported_turns"] for item in reported),
            "llm_calls": counters["llm_calls"],
        }
    summary = {
        "runs": len(runs), "elapsed_ms": {"total": round(sum(run["elapsed_ms"] for run in runs), 3),
                                         "mean": round(sum(run["elapsed_ms"] for run in runs) / len(runs), 3)},
        "stop_reasons": dict(sorted(stop_reasons.items())), "counters": dict(counters), "usage": usage,
        "http_requests": dict(http_requests),
        "argument_validity": {"valid": valid, "invalid": invalid, "rate": _rate(valid, valid + invalid)},
        "evidence_collection": {"successful_origins": origins, "runs_with_evidence": with_evidence,
                                "rate_per_execution": _rate(origins, counters["tools_executed"]),
                                "run_rate": _rate(with_evidence, len(runs))},
        "recovery": _recovery(recovery), "rejection_categories": dict(sorted(categories.items())),
    }
    if any("controlled_recovery" in run for run in runs):
        summary["controlled_recovery"] = _recovery(controlled)
    return summary
