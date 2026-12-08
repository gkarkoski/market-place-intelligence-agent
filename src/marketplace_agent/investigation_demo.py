"""Scripted provider paths for the offline CLI demonstration."""

from marketplace_agent.application.interfaces.llm import FinishReason, LlmResponse, ToolCall
from marketplace_agent.application.tools.marketplace import json_text
from marketplace_agent.infrastructure.llm.fake import FakeProvider


def make_demo_provider(scenario: str) -> FakeProvider:
    metrics = LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(ToolCall("call-1", "get_listing_metrics", {}),))
    if scenario == "price":
        follow_up = LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(
            ToolCall("call-2", "get_market_comparison", {}), ToolCall("call-3", "get_seller_metrics", {}),
        ))
        return FakeProvider((metrics, follow_up, _final(
            "The listing metrics, comparable asking prices and seller aggregate provide context for assessing price.",
            ["call-1", "call-2", "call-3"],
            ["Asking prices and observed contacts do not establish that price caused a conversion problem."],
        )))
    return FakeProvider((metrics, _final(
        "The listing metrics provide a first look at exposure, contacts and response timing.",
        ["call-1"], ["A single listing window cannot establish a comparative conversion baseline."],
    )))


def _final(summary: str, ids: list[str], uncertainties: list[str]) -> LlmResponse:
    return LlmResponse(FinishReason.STOP, text=json_text({
        "summary": summary, "evidence_call_ids": ids, "uncertainties": uncertainties,
    }))
