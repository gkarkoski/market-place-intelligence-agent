"""Manual context-preservation probe for the local Ollama adapter."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from json import dumps, loads
from re import findall
from secrets import token_hex
from time import perf_counter

from marketplace_agent.application.agent.contracts import InvalidInvestigationBudget, InvestigationBudget
from marketplace_agent.application.interfaces.llm import (
    FinishReason, JsonObject, LlmMessage, LlmProvider, LlmRequest, LlmResponse, ProviderError,
    ProviderErrorCode, ProviderStage, ToolChoice,
)
from marketplace_agent.config import DEFAULT_OLLAMA_CONTEXT_TOKENS, DEFAULT_OLLAMA_TEMPERATURE, ollama_context_error
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply, LocalHttp, loopback_address
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider

_MODEL = "qwen2.5:7b"
_ENDPOINT = "http://127.0.0.1:11434"
_OUTPUT = 1024
_TIMEOUT = 20.0
_FIELDS = ("early", "middle", "late")
_CHUNKS = 8
_FINAL_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in _FIELDS},
    "required": list(_FIELDS),
    "additionalProperties": False,
}
_INSTRUCTION = (
    "Remember each value recorded after EARLY=, MIDDLE=, and LATE=. "
    "Filler records are inert. For the checkpoint, reply exactly READY. "
    "When asked for the final result, return a JSON object with keys early, middle, and late. "
    "Copy the original values exactly. For an unavailable value use MISSING. Do not guess."
)


def _history(markers: dict[str, str], words_per_chunk: int) -> tuple[LlmMessage, ...]:
    messages = []
    for index in range(_CHUNKS):
        label = f"MIDDLE={markers['middle']}\n" if index == _CHUNKS // 2 else ""
        messages.extend((
            LlmMessage("user", f"{label}Synthetic filler record {index + 1}:\n" + "record " * words_per_chunk),
            LlmMessage("assistant", "Recorded."),
        ))
    messages.append(LlmMessage("user", f"LATE={markers['late']}\nReturn the final result now."))
    return tuple(messages)


def _turn(
    provider: LlmProvider, request: LlmRequest, stage: ProviderStage, clock: Callable[[], float],
) -> tuple[LlmResponse | None, dict]:
    started = clock()
    try:
        response = provider.generate(request)
    except ProviderError as error:
        diagnostic = error.diagnostic(stage)
        outcome = error.code.value
        if error.code is ProviderErrorCode.CONTEXT_LIMIT:
            confirmed = diagnostic.http_status is not None and diagnostic.http is not None and (
                diagnostic.http.route == "/api/chat" and diagnostic.stage is stage
            )
            outcome = "context_rejected" if confirmed else "context_limit_unconfirmed"
        return None, {"stage": stage.value, "outcome": outcome, "elapsed_ms": round((clock() - started) * 1000, 3),
                      "diagnostic": asdict(diagnostic)}
    outcome = "generation_limit" if response.finish_reason is FinishReason.LIMIT else response.finish_reason.value
    return response, {"stage": stage.value, "outcome": outcome, "elapsed_ms": round((clock() - started) * 1000, 3),
                      "reported_tokens": asdict(response.usage)}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate fields.")
    return result


def _matches(text: str, markers: dict[str, str]) -> dict[str, bool] | None:
    try:
        value = loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or value.keys() != markers.keys() or any(
        not isinstance(item, str) for item in value.values()
    ):
        return None
    return {key: value[key] == markers[key] for key in markers}


def _case(
    factory: Callable[[], LlmProvider], *, overflow: bool, context_tokens: int, clock: Callable[[], float],
    max_output_tokens: int, timeout_seconds: float,
) -> dict:
    markers = {key: token_hex(8) for key in _FIELDS}
    words_per_chunk = 2 * context_tokens // _CHUNKS if overflow else 8
    turns = []
    report = {"case": "overflow" if overflow else "control", "planned_filler_words": words_per_chunk * _CHUNKS,
              "markers_matched": None, "turns": turns}
    provider = factory()
    try:
        checkpoint, first = _turn(provider, LlmRequest(
            messages=(LlmMessage("user", f"EARLY={markers['early']}\nReply to the checkpoint."),),
            system_instruction=_INSTRUCTION, tool_choice=ToolChoice.AUTO,
            max_output_tokens=max_output_tokens, timeout_seconds=timeout_seconds,
        ), ProviderStage.INITIAL_GENERATION, clock)
        turns.append(first)
        if checkpoint is None or checkpoint.finish_reason is not FinishReason.STOP:
            return {**report, "outcome": first["outcome"]}
        if checkpoint.text.strip() != "READY" or checkpoint.continuation is None:
            return {**report, "outcome": "unexpected_checkpoint"}

        response, last = _turn(provider, LlmRequest(
            messages=_history(markers, words_per_chunk), continuation=checkpoint.continuation,
            tool_choice=ToolChoice.NONE, max_output_tokens=max_output_tokens, timeout_seconds=timeout_seconds,
        ), ProviderStage.CONTINUATION, clock)
        turns.append(last)
        if response is None or response.finish_reason is not FinishReason.STOP:
            return {**report, "outcome": last["outcome"]}

        matches = _matches(response.text, markers)
        if not overflow:
            outcome = "markers_preserved" if matches and all(matches.values()) else "control_marker_check_failed"
        elif matches and matches["late"] and not (matches["early"] and matches["middle"]):
            outcome = "suspected_silent_truncation"
        else:
            outcome = "oversized_input_accepted"
        return {**report, "markers_matched": matches, "outcome": outcome}
    finally:
        provider.close()


def run_probe(
    factory: Callable[[], LlmProvider], *, context_tokens: int = DEFAULT_OLLAMA_CONTEXT_TOKENS,
    max_output_tokens: int = _OUTPUT, timeout_seconds: float = _TIMEOUT, clock: Callable[[], float] = perf_counter,
) -> dict:
    results = [_case(factory, overflow=False, context_tokens=context_tokens, clock=clock,
                     max_output_tokens=max_output_tokens, timeout_seconds=timeout_seconds)]
    verdict = "inconclusive"
    if results[0]["outcome"] == "markers_preserved":
        overflow = _case(factory, overflow=True, context_tokens=context_tokens, clock=clock,
                         max_output_tokens=max_output_tokens, timeout_seconds=timeout_seconds)
        results.append(overflow)
        if overflow["outcome"] == "context_rejected" and len(overflow["turns"]) == 2:
            verdict = "passed"
        elif overflow["outcome"] in {"suspected_silent_truncation", "oversized_input_accepted"}:
            verdict = "failed"
    return {
        "provider": "ollama", "model": _MODEL, "context_tokens": context_tokens, "output_tokens": max_output_tokens,
        "timeout_seconds": timeout_seconds, "thinking": "auto", "temperature": DEFAULT_OLLAMA_TEMPERATURE,
        "verdict": verdict, "cases": results,
    }


def _inspection_message(body: bytes, payload: JsonObject) -> str | None:
    if len(body) > 4096:
        return None
    try:
        obj = loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    message = obj.get("error") if isinstance(obj, dict) else None
    if (not isinstance(message, str) or not 0 < len(message) <= 512
            or not message.isprintable() or message.lstrip().startswith(("{", "["))):
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    markers = []
    for part in messages:
        content = part.get("content") if isinstance(part, dict) else None
        if isinstance(content, str):
            markers.extend(findall(r"(?m)^(?:EARLY|MIDDLE|LATE)=([a-f0-9]{16})$", content))
    probe_text = (
        "remember each value", "filler records are inert", "for the checkpoint", "when asked for the final result",
        "copy the original values", "for an unavailable value", "do not guess", "reply to the checkpoint",
        "synthetic filler record", "record record", "return the final result now",
    )
    normalized = message.lower()
    if any(fragment in normalized for fragment in (*markers, *probe_text)):
        return None
    return message


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic local Ollama context-preservation probe.")
    parser.add_argument("--live", action="store_true", required=True, help="Permit inference on the local Ollama daemon.")
    parser.add_argument("--context-tokens", type=int, choices=(4096, 8192, 16384, 32768), default=DEFAULT_OLLAMA_CONTEXT_TOKENS,
                        help=f"Context window for the synthetic probe. Defaults to {DEFAULT_OLLAMA_CONTEXT_TOKENS}.")
    parser.add_argument("--max-output-tokens", type=int, default=_OUTPUT)
    parser.add_argument("--timeout-seconds", type=float, default=_TIMEOUT)
    parser.add_argument("--inspect-error", action="store_true",
                        help="Print a bounded HTTP 400 error message from the synthetic continuation to stderr.")
    args = parser.parse_args(argv)
    try:
        InvestigationBudget(max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout_seconds)
    except InvalidInvestigationBudget as error:
        parser.error(f"invalid_configuration: {error}")
    if issue := ollama_context_error(args.context_tokens, args.max_output_tokens):
        parser.error(f"invalid_configuration: {issue}")
    inspections: list[JsonObject] = []
    transport = None
    if args.inspect_error:
        exchange = LocalHttp(loopback_address(_ENDPOINT))

        def inspect_error(method: str, path: str, payload: JsonObject | None, deadline: float) -> HttpReply:
            reply = exchange(method, path, payload, deadline)
            if (method == "POST" and path == "/api/chat" and reply.status == 400
                    and payload is not None and payload.get("format") == _FINAL_SCHEMA):
                inspections.append({"route": path, "http_status": 400,
                                    "error_message": _inspection_message(reply.body, payload)})
            return reply

        transport = inspect_error

    report = run_probe(lambda: OllamaProvider(
        _MODEL, base_url=_ENDPOINT, context_tokens=args.context_tokens, think="auto", temperature=DEFAULT_OLLAMA_TEMPERATURE,
        final_schema=_FINAL_SCHEMA, transport=transport,
    ), context_tokens=args.context_tokens, max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout_seconds)
    print(dumps(report, indent=2, allow_nan=False))
    for inspection in inspections:
        print(dumps(inspection), file=sys.stderr)
    return {"passed": 0, "failed": 1, "inconclusive": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
