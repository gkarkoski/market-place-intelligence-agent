"""End-to-end scoped reads with a simulated Ollama REST exchange."""

from collections import deque
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from json import dumps, loads
from pathlib import Path

import pytest

from marketplace_agent.application.agent.contracts import (
    DEDICATED_SYNTHESIS_SCHEMA, PRELIMINARY_ANALYSIS_SCHEMA, InvestigationBudget, InvestigationRequest, StopReason,
    with_follow_up_request, with_review_request,
)
from marketplace_agent.application.agent.service import (
    AUTHORIZED_SCOPE_INSTRUCTION, BASE_INVESTIGATION_INSTRUCTION, InvestigationService,
)
from marketplace_agent.application.tools.marketplace import ToolRegistry
from marketplace_agent.diagnostics import ollama_tool_calling as experiment
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider
from marketplace_agent.infrastructure.persistence.investigation_reads import SQLiteInvestigationReader
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore
from marketplace_agent.infrastructure.persistence.marketplace import dataset_fingerprint
from marketplace_agent.infrastructure.persistence.sqlite import connect, migrate
from marketplace_agent.main import main

MODEL = "qwen2.5:7b"


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "ollama.sqlite3"
    posted = int(datetime(2026, 11, 30, tzinfo=UTC).timestamp())
    with connect(path, writable=True) as connection:
        migrate(connection)
        connection.execute("INSERT INTO categories VALUES ('home', 'Home')")
        connection.execute("INSERT INTO product_families VALUES ('chair', 'home', 'Chair')")
        connection.execute("INSERT INTO sellers VALUES ('seller', 0)")
        connection.execute(
            """INSERT INTO listings VALUES ('subject', 'seller', 'home', 'chair', 'SP', 'used',
               'Fixture title', 'Fixture description', 800, 1, ?)""",
            (posted,),
        )
        connection.execute("INSERT INTO listing_metric_days VALUES ('subject', '2026-11-30', 123, NULL)")
        connection.execute("INSERT INTO seed_metadata VALUES (1, 42, 1, '2026-12-01', 1000, ?)", ("0" * 64,))
    return path


def completion(content="", *, calls=None, reason="stop"):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {"done": True, "done_reason": reason, "message": message, "prompt_eval_count": 20, "eval_count": 7}


def tool(name, arguments=None, *, native_id=None):
    call = {"function": {"name": name, "arguments": {} if arguments is None else arguments}}
    if native_id is not None:
        call["id"] = native_id
    return call


def final(citations):
    return completion(dumps({"summary": "Fixture evidence.", "evidence_call_ids": citations, "uncertainties": []}))


def _insufficient():
    return completion(dumps({"summary": "Insufficient fixture evidence.", "evidence_call_ids": [],
                             "uncertainties": ["insufficient_evidence"]}))


class Exchange:
    def __init__(self, *turns):
        self.turns = deque(turns)
        self.calls = []

    def __call__(self, method, path, payload, deadline):
        self.calls.append((method, path, payload, deadline))
        if path == "/api/chat":
            value = self.turns.popleft()
        elif path == "/api/show":
            value = {"capabilities": ["completion", "tools"], "serving_context_length": payload["options"]["num_ctx"]}
        else:
            value = {
                "/api/version": {"version": "0.40.21"},
                "/api/status": {"cloud": {"disabled": True}},
            }[path]
        if callable(value):
            value = value()
        return value if isinstance(value, HttpReply) else HttpReply(200, dumps(value).encode())


def run(database, exchange, budget=InvestigationBudget(llm_calls=2), *, clock=None):
    options = {} if clock is None else {"clock": clock}
    with connect(database) as connection:
        service = InvestigationService(
            SQLiteInvestigationReader(connection),
            lambda: OllamaProvider(MODEL, transport=exchange, final_schema=PRELIMINARY_ANALYSIS_SCHEMA, **options),
            provider="ollama", model=MODEL, **options,
        )
        return service.investigate(InvestigationRequest("subject", budget=budget))


@pytest.mark.parametrize(("citations", "expected"), [
    (["call-1", "call-2"], StopReason.COMPLETED),
    (["native-b"], StopReason.INVALID_FINAL),
    (["call-3"], StopReason.INVALID_FINAL),
    (["call-1", "call-1"], StopReason.INVALID_FINAL),
])
def test_scoped_sqlite_reads_and_evidence_references(database, citations, expected):
    exchange = Exchange(completion(calls=[
        tool("get_listing_metrics"),
        tool("get_listing_metrics", native_id="native-b"),
        tool("get_conversations", {"listing_id": "out-of-scope"}, native_id="native-c"),
    ]), final(citations))
    physical = database.read_bytes()
    result = run(database, exchange)
    assert result.stop_reason is expected
    assert result.counters.llm_calls == 2 and result.counters.tools_executed == 1
    assert result.counters.tools_reused == 1 and result.counters.tools_rejected == 1
    assert [ref.call_id for ref in result.evidence] == ["call-1", "call-2"]
    assert result.evidence[0].excerpt["observed_views"] == 123
    assert result.evidence[1].original_call_id == "call-1"
    initial = exchange.calls[-2][2]
    assert "format" not in initial
    assert {entry["function"]["name"] for entry in initial["tools"]} == {
        "get_listing", "get_listing_metrics", "get_market_comparison", "get_seller_metrics",
        "get_category_metrics", "get_conversations",
    }
    continuation = exchange.calls[-1][2]
    assert continuation["format"] == PRELIMINARY_ANALYSIS_SCHEMA and "tools" not in continuation
    assert continuation["messages"][:2] == initial["messages"]
    tool_messages = [m for m in continuation["messages"] if m["role"] == "tool"]
    assert [m.get("tool_call_id") for m in tool_messages] == [None, "native-b", "native-c"]
    contents = [loads(m["content"]) for m in tool_messages]
    assert [message["call_id"] for message in contents] == ["call-1", "call-2", "call-3"]
    assert [message["is_error"] for message in contents] == [False, False, True]
    assert contents[2]["payload"]["error"]["code"] == "invalid_arguments"
    assert contents[2]["payload"]["validation_feedback"]["category"] == "unexpected_properties"
    assert result.usage["input_tokens"].reported_sum == 40 and result.usage["total_tokens"].reported_sum is None
    assert database.read_bytes() == physical


def test_context_limit_aborts_with_prior_evidence_and_without_retry(database):
    reply = HttpReply(400, b'{"error":"the input length exceeds the context length"}')
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), reply)
    result = run(database, exchange)
    assert result.stop_reason is StopReason.PROVIDER_ERROR and result.error_code == "context_limit"
    diagnostic, = [e.provider_diagnostic for e in result.trace if e.provider_diagnostic]
    assert diagnostic.category == "context_limit" and diagnostic.stage == "continuation"
    assert not result.retryable and result.evidence[0].excerpt["observed_views"] == 123
    assert len(exchange.calls) == 5
    sent = exchange.calls[-1][2]
    assert sent["truncate"] is sent["shift"] is False and len(sent["messages"]) == 4


@pytest.mark.parametrize(("budget", "stop"), [
    (InvestigationBudget(), StopReason.PROVIDER_ERROR),
    (InvestigationBudget(deadline_seconds=5), StopReason.DEADLINE),
])
def test_request_timeout_remains_distinct_from_investigation_deadline(database, budget, stop):
    now = [0.0]

    def slow_turn():
        now[0] = 21 if budget.deadline_seconds == 120 else 6
        return final([])

    exchange = Exchange(slow_turn)
    result = run(database, exchange, budget, clock=lambda: now[0])
    assert result.stop_reason is stop and result.error_code == "timeout"
    diagnostic, = [e.provider_diagnostic for e in result.trace if e.provider_diagnostic]
    assert diagnostic.category == "request_timeout"
    assert {deadline for _, _, _, deadline in exchange.calls} == {min(20, budget.deadline_seconds)}
    assert len(exchange.calls) == 4


def test_generation_limit_is_distinct_and_never_executes_partial_calls(database):
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")], reason="length"))
    result = run(database, exchange)
    assert result.stop_reason is StopReason.PROVIDER_LIMIT and result.error_code is None
    assert result.counters.tools_requested == 0 and not result.evidence
    assert any(e.stage == "llm" and e.outcome == "limit" for e in result.trace)


@pytest.mark.parametrize("command", [
    ["provider-smoke", "--provider", "ollama", "--model", MODEL],
    ["provider-smoke", "--live", "--provider", "ollama"],
    ["investigate", "--listing-id", "subject", "--provider", "ollama", "--model", MODEL],
    ["investigate", "--listing-id", "subject", "--provider", "ollama", "--live"],
])
def test_ollama_requires_explicit_live_provider_and_model(database, monkeypatch, capsys, command):
    def unexpected(*args, **kwargs):
        pytest.fail("Unapproved provider construction.")

    monkeypatch.setattr("marketplace_agent.provider_smoke.OllamaProvider", unexpected)
    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider", unexpected)
    args = [*command, "--db", str(database)] if command[0] == "investigate" else command
    assert main(args) in (1, 2)
    assert "invalid_configuration" in capsys.readouterr().err


@pytest.mark.parametrize(("context", "output", "timeout"), [(4096, 1024, 20), (32768, 8192, 300)])
def test_explicit_ollama_smoke_exercises_real_adapter_without_gemini(database, monkeypatch, capsys, context, output, timeout):
    exchange = Exchange(completion(calls=[tool("read_fixture", {"code": "smoke"})]), completion("violet-4242"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "private-key")
    monkeypatch.setattr("marketplace_agent.provider_smoke.OllamaProvider",
                        lambda model, **options: OllamaProvider(model, transport=exchange, **options))
    status = main(["provider-smoke", "--live", "--provider", "ollama", "--model", MODEL,
                   "--ollama-context-tokens", str(context), "--ollama-temperature", "0.4",
                   "--max-output-tokens", str(output), "--timeout-seconds", str(timeout)])
    capture = capsys.readouterr()
    assert status == 0 and capture.out == "Provider smoke passed (ollama).\n"
    report = loads(capture.err)
    assert report["provider"] == "ollama" and report["model"] == MODEL and report["context_tokens"] == context
    assert report["temperature"] == 0.4 and report["timeout_seconds"] == timeout
    assert all(payload["options"] == {"num_ctx": context, "num_predict": output, "temperature": 0.4}
               for payload in _chat_payloads(exchange))
    assert "private-key" not in capture.err and len(exchange.calls) == 5
    assert "tools" in exchange.calls[-2][2] and "tools" not in exchange.calls[-1][2]


def test_investigate_cli_explicitly_composes_selected_ollama_model(database, monkeypatch, capsys):
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), final(["call-1"]))
    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider",
                        lambda model, **options: OllamaProvider(model, transport=exchange, **options))
    assert main([
        "investigate", "--listing-id", "subject", "--db", str(database), "--live", "--provider", "ollama",
        "--model", MODEL, "--llm-calls", "2", "--trace",
    ]) == 0
    report = loads(capsys.readouterr().out)
    assert report["stop_reason"] == "completed"
    assert report["provider"] == "ollama" and report["model"] == MODEL
    assert report["provider_settings"] == {"context_tokens_requested": 8192, "think": "auto", "temperature": 0,
                                           "timeout_seconds": 20, "max_output_tokens": 1024}
    assert exchange.calls[-1][2]["model"] == MODEL


def _synthesis_run(database, exchange, monkeypatch, capsys, *options):
    providers = []

    def make_provider(model, **settings):
        if providers:
            assert providers[-1]._closed
        provider = OllamaProvider(model, transport=exchange, **settings)
        providers.append(provider)
        return provider

    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider", make_provider)
    status = main(["investigate", "--listing-id", "subject", "--db", str(database), "--live", "--provider", "ollama",
                   "--model", MODEL, "--collection-rounds", "2", "--trace", *options])
    assert all(provider._closed for provider in providers)
    return status, loads(capsys.readouterr().out), _chat_payloads(exchange)


@pytest.mark.parametrize(("citations", "stop"), [(["call-1", "call-3"], "completed"),
                                                (["call-1"], "insufficient_evidence")])
def test_first_sufficient_batch_moves_to_fresh_synthesis_without_tools(database, monkeypatch, capsys, citations, stop):
    with connect(database, writable=True) as connection:
        connection.executemany(
            """INSERT INTO listings SELECT ?, seller_id, category_id, product_family_id, region, condition,
               title, description, price_cents, photo_count, published_at FROM listings WHERE id='subject'""",
            [(f"other-{index}",) for index in range(5)],
        )
    first = completion(calls=[tool("get_listing_metrics"), tool("get_listing", {"seller_id": "out-of-scope"}),
                              tool("get_market_comparison")])
    exchange = Exchange(first, final(citations))
    status, result, (collect, synthesize) = _synthesis_run(database, exchange, monkeypatch, capsys)
    assert status == (0 if stop == "completed" else 1) and result["stop_reason"] == stop
    assert result["evidence_status"] == ("unassessed" if stop == "completed" else "insufficient")
    assert result["counters"]["llm_calls"] == 2 and result["counters"]["tools_executed"] == 2
    assert result["counters"]["tools_rejected"] == 1
    assert [event["stage"] for event in result["trace"] if event["outcome"] == "started"] == ["collection", "synthesis"]
    assert all(event["outcome"] != "ended_with_open_gap" for event in result["trace"])
    assert len(collect["tools"]) == 7 and "format" not in collect
    assert any(tool["function"]["name"] == "get_previous_investigations" for tool in collect["tools"])
    assert "Batch independent, complementary reads" in collect["messages"][0]["content"]
    assert "Collection rounds remaining, including this round: 2." in collect["messages"][0]["content"]
    assert "tools" not in synthesize
    assert synthesize["format"] == with_follow_up_request(with_review_request(DEDICATED_SYNTHESIS_SCHEMA))
    assert len(synthesize["messages"]) == 2 and [m["role"] for m in synthesize["messages"]] == ["system", "user"]
    assert all(payload["truncate"] is payload["shift"] is False and payload["model"] == MODEL
               for payload in (collect, synthesize))
    evidence = loads(synthesize["messages"][-1]["content"])
    assert evidence["scope"] == loads(collect["messages"][-1]["content"])
    assert [item["call_id"] for item in evidence["evidence"]] == ["call-1", "call-3"]
    assert evidence["evidence"][0]["payload"]["views"]["observed"] == 123
    assert evidence["conversion_assessment_basis"] == {"available": True, "listing_metrics_call_id": "call-1",
                                                       "reference_call_ids": ["call-3"]}
    assert "out-of-scope" not in dumps(synthesize) and evidence["collection_found_new_evidence"] is True


def test_dedicated_synthesis_can_request_review_for_insufficient_evidence(database, monkeypatch, capsys):
    proposal = {"reason": "A human should verify whether another benchmark is available.", "evidence_call_ids": ["call-1"]}
    response = completion(dumps({
        "summary": "The listing metrics need a peer comparison.",
        "evidence_call_ids": ["call-1"], "uncertainties": ["insufficient_evidence"], "review_request": proposal,
        "hypotheses": [], "recommendations": [],
    }))
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), response)
    status, result, (collection, synthesis) = _synthesis_run(
        database, exchange, monkeypatch, capsys, "--collection-rounds", "1",
    )
    assert "review_request" not in collection["messages"][0]["content"]
    assert "review_request" in synthesis["messages"][0]["content"]
    assert "review_request" not in synthesis["format"]["required"] and "tools" not in synthesis
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["review_request"] == proposal
    scope = ["--db", str(database), "--listing-id", "subject", "--run-id", result["run_id"]]
    assert main(["review", "show", *scope]) == 0
    shown = loads(capsys.readouterr().out)
    assert shown["review"]["status"] == "pending" and shown["investigation"]["review_request"] == proposal
    assert shown["investigation"]["facts"] == result["facts"]


def test_model_can_propose_follow_up_for_an_uncited_gap(database, monkeypatch, capsys):
    due_date = max(datetime.now(UTC).date(), date(2026, 12, 1)) + timedelta(days=2)
    proposal = {
        "reason": "Investigate again after missing coverage can be verified.",
        "evidence_call_ids": [],
        "due_date": due_date.isoformat(),
    }
    response = completion(dumps({
        "summary": "Current coverage is insufficient.",
        "evidence_call_ids": [], "uncertainties": ["insufficient_evidence"], "follow_up_request": proposal,
        "hypotheses": [], "recommendations": [],
    }))
    exchange = Exchange(completion("Stop collection."), response)
    status, result, (collect, synthesis) = _synthesis_run(database, exchange, monkeypatch, capsys)
    assert "follow_up_request" not in collect["messages"][0]["content"]
    assert "follow_up_request" in synthesis["messages"][0]["content"] and "tools" not in synthesis
    scope = loads(synthesis["messages"][-1]["content"])["scope"]
    assert date.fromisoformat(scope["follow_up_after"]) == due_date - timedelta(days=2)
    assert "follow_up_request" not in synthesis["format"]["required"]
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["follow_up_request"] == proposal and result["evidence"] == []
    assert main(["follow-up", "list", "--db", str(database), "--listing-id", "subject"]) == 0
    task, = loads(capsys.readouterr().out)
    assert task["status"] == "pending" and task["run_id"] == result["run_id"]


@pytest.mark.parametrize("reference", ["get_seller_metrics", "get_category_metrics"])
def test_collection_guides_a_reference_gap_and_reuses_duplicate_reads(database, monkeypatch, capsys, reference):
    with connect(database, writable=True) as connection:
        connection.execute(
            """INSERT INTO listings SELECT 'other', seller_id, category_id, product_family_id, region, condition,
               title, description, price_cents, photo_count, published_at FROM listings WHERE id='subject'""",
        )
        connection.execute("INSERT INTO listing_metric_days VALUES ('other', '2026-11-30', 100, NULL)")

    first = completion(calls=[tool("get_listing_metrics", native_id="metrics")])
    hypothesis = {"statement": "Differences in visibility may be relevant.", "evidence_call_ids": ["call-1", "call-3"]}
    reference_entity = "seller" if reference == "get_seller_metrics" else "category"
    recommendation = {"statement": "Compare visibility across covered listing days.", "evidence_call_ids": ["call-3"],
                      "fact_checks": [{"field": f"comparison.{reference_entity}.listing_contact_rate_vs_reference",
                                       "expected": "equal"}]}
    uncertainty = "The observed association does not establish a cause."
    second = completion(calls=[tool("get_listing_metrics"), tool(reference)])
    exchange = Exchange(first, second, completion(dumps({
        "summary": "Consider visibility with the available reference.", "evidence_call_ids": ["call-1", "call-3"],
        "uncertainties": [uncertainty], "hypotheses": [hypothesis], "recommendations": [recommendation],
    })))
    status, result, (initial, continuation, synthesis) = _synthesis_run(database, exchange, monkeypatch, capsys)
    assert status == 0 and result["stop_reason"] == "completed"
    assert continuation["messages"][:2] == initial["messages"] and continuation["messages"][2] == first["message"]
    delivered = continuation["messages"][-1]
    assert delivered["tool_call_id"] == "metrics" and loads(delivered["content"])["call_id"] == "call-1"
    assert loads(delivered["content"])["payload"]["investigation_guidance"] == {
        "assessment_gap": "usable_reference_missing", "completed_single_response_reads": ["get_listing_metrics"],
        "collection_rounds_remaining": 1,
    }
    counters = result["counters"]
    assert counters["llm_calls"] == counters["tools_requested"] == counters["tools_admitted"] == 3
    assert (counters["tools_executed"], counters["tools_reused"], counters["tools_rejected"]) == (2, 1, 0)
    assert result["evidence"][1]["original_call_id"] == "call-1" and result["evidence"][1]["excerpt"] is None
    assert "investigation_guidance" not in dumps(result["facts"]) and "investigation_guidance" not in dumps(synthesis)
    assert result["analysis"]["uncertainties"] == [uncertainty]
    assert result["interpretation"] == {"hypotheses": [{**hypothesis, "fact_checks": []}],
                                        "recommendations": [recommendation]}
    assert result["decision_validation"] == {"model_text_status": "inconclusive",
                                             "hypotheses": [{"basis_status": "inconclusive", "checks": []}],
                                             "recommendations": [{"basis_status": "not_supported", "checks": [{
                                                 "field": recommendation["fact_checks"][0]["field"], "status": "not_supported",
                                                 "reason": "missing_fact_citation", "evidence_call_ids": ["call-1", "call-3"],
                                                 "observed": None,
                                             }]}]}
    assert [item["call_id"] for item in result["facts"]["evidence"]] == ["call-1", "call-3"]
    fields = loads(synthesis["messages"][-1]["content"])["checkable_fields"]
    comparison_field = recommendation["fact_checks"][0]["field"]
    assert [group["evidence_call_ids"] for group in fields if comparison_field in group["fields"]] == [["call-1", "call-3"]]
    assert all("call-2" not in group["evidence_call_ids"] for group in fields)


def test_collection_reports_unavailable_listing_coverage_and_respects_the_models_stop(database, monkeypatch, capsys):
    # Keep the history availability field identical in the two byte-budget scenarios.
    monkeypatch.setattr(SQLiteInvestigationStore, "save", lambda self, record: True)
    with connect(database, writable=True) as connection:
        connection.execute("DELETE FROM listing_metric_days")

    insufficient = completion(dumps({"summary": "Coverage is missing.", "evidence_call_ids": ["call-1"],
                                     "uncertainties": ["insufficient_evidence"], "hypotheses": [], "recommendations": []}))

    def exchange():
        return Exchange(completion(calls=[tool("get_listing_metrics")]),
                        completion("No additional read can restore listing coverage."), insufficient)

    status, result, (_, continuation, synthesis) = _synthesis_run(database, exchange(), monkeypatch, capsys)
    guidance = loads(continuation["messages"][-1]["content"])["payload"]["investigation_guidance"]
    assert guidance["assessment_gap"] == "listing_contact_rate_unavailable" and guidance["reason"] == "no_coverage"
    assert guidance["collection_rounds_remaining"] == 1
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["interpretation"] == {"hypotheses": [], "recommendations": []}
    assert result["counters"]["tools_executed"] == 1 and result["facts"]["evidence"][0]["payload"]["contact_rate"] is None
    assert loads(synthesis["messages"][-1]["content"])["collection_found_new_evidence"] is True
    gap, = [event for event in result["trace"] if event["outcome"] == "ended_with_open_gap"]
    assert (gap["stage"], gap["code"], gap["assessment_gap"]) == (
        "collection", "model_stopped", "listing_contact_rate_unavailable",
    )

    context_limit = result["counters"]["context_bytes_sent"] - 1
    status, bounded, (_, continuation, _) = _synthesis_run(database, exchange(), monkeypatch, capsys,
                                                            "--context-bytes", str(context_limit))
    payload = loads(continuation["messages"][-1]["content"])["payload"]
    assert "investigation_guidance" not in payload and payload["contact_rate"] is None
    assert status == 1 and bounded["stop_reason"] == result["stop_reason"]
    assert bounded["facts"] == result["facts"] and bounded["counters"]["context_bytes_sent"] <= context_limit


def test_collection_traces_a_reference_gap_at_round_limit_after_two_successful_reads(database, monkeypatch, capsys):
    exchange = Exchange(completion(calls=[tool("get_listing")]), completion(calls=[tool("get_listing_metrics")]),
                        final(["call-1", "call-2"]))
    status, result, (_, continuation, synthesis) = _synthesis_run(database, exchange, monkeypatch, capsys)
    guidance = loads(continuation["messages"][-1]["content"])["payload"]["investigation_guidance"]
    assert guidance["assessment_gap"] == "listing_metrics_missing" and guidance["collection_rounds_remaining"] == 1
    gap, = [event for event in result["trace"] if event["outcome"] == "ended_with_open_gap"]
    assert gap["code"] == "round_limit" and gap["assessment_gap"] == "usable_reference_missing"
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["counters"]["llm_calls"] == 3 and result["counters"]["tools_executed"] == 2
    assert "tools" not in synthesis


def test_collection_replays_invalid_call_feedback_and_reserves_the_last_turn_for_synthesis(database, monkeypatch, capsys):
    first = completion(calls=[tool("get_listing", {"seller_id": "unauthorized"}, native_id="original")])
    exchange = Exchange(first, completion(calls=[tool("get_listing")]), final(["call-2"]))
    status, result, (first_request, retry, synthesize) = _synthesis_run(
        database, exchange, monkeypatch, capsys, "--llm-calls", "3",
    )
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["counters"]["llm_calls"] == 3 and result["counters"]["tools_executed"] == 1
    assert retry["messages"][:2] == first_request["messages"] and retry["messages"][2] == first["message"]
    assert retry["messages"][3]["tool_call_id"] == "original" and loads(retry["messages"][3]["content"])["is_error"]
    assert "unauthorized" not in dumps(synthesize) and "tools" not in synthesize


@pytest.mark.parametrize(("llm_calls", "rounds", "collection_turns"), [(2, 2, 1), (6, 1, 1), (6, 2, 2)])
def test_reserving_synthesis_leaves_an_insufficient_result_when_collection_yields_no_evidence(
    database, monkeypatch, capsys, llm_calls, rounds, collection_turns,
):
    rejected = completion(calls=[tool("get_listing", {"seller_id": "unauthorized"})])
    exchange = Exchange(*([rejected] * collection_turns), _insufficient())
    status, result, requests = _synthesis_run(database, exchange, monkeypatch, capsys,
                                               "--llm-calls", str(llm_calls), "--collection-rounds", str(rounds))
    assert status == 1 and result["stop_reason"] == "insufficient_evidence" and result["evidence_status"] == "insufficient"
    assert result["analysis"]["uncertainties"] == ["insufficient_evidence"]
    assert result["counters"]["llm_calls"] == len(requests) == collection_turns + 1
    assert f"Collection rounds remaining, including this round: {collection_turns}." in requests[0]["messages"][0]["content"]
    assert loads(requests[-1]["messages"][-1]["content"])["evidence"] == []


@pytest.mark.parametrize(("response", "reason", "diagnosis"), [
    (final(["private-provider-value"]), "invalid_final", ("invalid_evidence_reference", "$.evidence_call_ids[0]")),
    (completion('{"summary":"private-provider-value'), "invalid_final", ("invalid_json", "$")),
    (completion("partial", calls=[tool("get_listing")], reason="length"), "provider_limit", None),
    (completion(calls=[tool("get_listing")]), "invalid_protocol", None),
])
def test_synthesis_rejects_invalid_or_limited_output_and_keeps_prior_evidence(
    database, monkeypatch, capsys, response, reason, diagnosis,
):
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), response)
    status, result, _ = _synthesis_run(database, exchange, monkeypatch, capsys, "--collection-rounds", "1")
    assert status == 1 and result["stop_reason"] == reason and result["analysis"] is None
    assert result["counters"]["tools_executed"] == 1 and [ref["call_id"] for ref in result["evidence"]] == ["call-1"]
    assert result["facts"]["evidence"][0]["payload"]["views"]["observed"] == 123
    failures = [(event["code"], event["field_path"]) for event in result["trace"]
                if event["stage"] == "synthesis" and event["outcome"] == "invalid_final"]
    assert failures == ([diagnosis] if diagnosis else [])
    assert "private-provider-value" not in dumps(result)


@pytest.mark.parametrize("references", [["invented"], ["call-2"], ["call-1", "call-1"], []])
def test_synthesis_proposals_require_unique_cited_original_evidence(database, monkeypatch, capsys, references):
    exchange = Exchange(completion(calls=[tool("get_listing_metrics"), tool("get_listing_metrics")]), completion(dumps({
        "summary": "Fixture evidence.", "evidence_call_ids": ["call-1"], "uncertainties": [],
        "hypotheses": [{"statement": "Check visibility.", "evidence_call_ids": references}], "recommendations": [],
    })))
    status, result, _ = _synthesis_run(database, exchange, monkeypatch, capsys, "--collection-rounds", "1")
    assert status == 1 and result["stop_reason"] == "invalid_final" and result["analysis"] is None
    assert "decision_validation" not in result and "interpretation" not in result
    assert result["facts"]["evidence"][0]["call_id"] == "call-1"
    assert result["counters"]["tools_reused"] == 1


@pytest.mark.parametrize(("invalid_check", "code", "suffix"), [
    ({"field": "listing.contact_rate", "expected": None}, "invalid_fact_check_value", ".expected"),
    ({"field": "listing.contact_rate", "expected": float("nan")}, "invalid_fact_check_value", ".expected"),
    ({"field": "listing.views.observed", "expected": 123}, "duplicate_fact_check", ".field"),
    ({"field": "private-provider-value", "expected": 0}, "invalid_fact_check_field", ".field"),
    ({"private-provider-value": 0}, "invalid_fact_check_fields", ""),
])
def test_synthesis_rejects_only_the_bad_premise(database, monkeypatch, capsys, invalid_check, code, suffix):
    valid = {"field": "listing.views.observed", "expected": 123}
    following = {"field": "listing.views.expected_days", "expected": 1}
    recommendation = {"statement": "Review the covered day.", "evidence_call_ids": ["call-1"], "fact_checks": [following]}
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), completion(dumps({
        "summary": "Fixture premise.", "evidence_call_ids": ["call-1"], "uncertainties": ["insufficient_evidence"],
        "hypotheses": [{"statement": "Check coverage.", "evidence_call_ids": ["call-1"],
                        "fact_checks": [valid, invalid_check, following]}],
        "recommendations": [recommendation],
    })))
    status, result, _ = _synthesis_run(database, exchange, monkeypatch, capsys, "--collection-rounds", "1")
    assert status == 1 and result["stop_reason"] == "insufficient_evidence"
    assert result["analysis"]["summary"] == "Fixture premise." and result["facts"]["evidence"][0]["call_id"] == "call-1"
    path = f"$.hypotheses[0].fact_checks[1]{suffix}"
    rejected = {"code": code, "field_path": path, "status": "not_supported"}
    hypothesis, = result["interpretation"]["hypotheses"]
    assert hypothesis["fact_checks"] == [valid, rejected, following]
    assert result["interpretation"]["recommendations"] == [recommendation]
    review, = result["decision_validation"]["hypotheses"]
    assert review["basis_status"] == "not_supported" and review["checks"][1] == rejected
    assert [check["status"] for check in review["checks"]] == ["supported", "not_supported", "supported"]
    assert result["decision_validation"]["recommendations"][0]["basis_status"] == "supported"
    invalid, = [event for event in result["trace"] if event["stage"] == "synthesis" and event["outcome"] == "fact_check_rejected"]
    assert invalid["code"] == code and invalid["field_path"] == path
    assert "private-provider-value" not in dumps(result)


@pytest.mark.parametrize("checks", [None, [{"field": "listing.views.observed", "expected": 123}] * 4])
def test_synthesis_keeps_fact_check_array_shape_and_limit_strict(database, monkeypatch, capsys, checks):
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), completion(dumps({
        "summary": "Fixture premise.", "evidence_call_ids": ["call-1"], "uncertainties": [], "recommendations": [],
        "hypotheses": [{"statement": "Check visibility.", "evidence_call_ids": ["call-1"], "fact_checks": checks}],
    })))
    status, result, _ = _synthesis_run(database, exchange, monkeypatch, capsys, "--collection-rounds", "1")
    assert status == 1 and result["stop_reason"] == "invalid_final" and result["analysis"] is None
    invalid, = [event for event in result["trace"] if event["stage"] == "synthesis" and event["outcome"] == "invalid_final"]
    assert (invalid["code"], invalid["field_path"]) == ("invalid_fact_checks", "$.hypotheses[0].fact_checks")


@pytest.mark.parametrize("listing_has_coverage", [True, False], ids=["jacket-regression", "cavaquinho-regression"])
def test_cli_facts_come_from_scoped_reads_even_when_model_text_distorts_them(
    database, monkeypatch, capsys, listing_has_coverage,
):
    day = int(datetime(2026, 11, 30, tzinfo=UTC).timestamp())
    with connect(database, writable=True) as connection:
        connection.execute(
            """INSERT INTO listings SELECT 'peer', seller_id, category_id, product_family_id, 'RJ', condition,
               title, description, price_cents, photo_count, published_at FROM listings WHERE id='subject'""",
        )
        connection.execute("INSERT INTO listing_metric_days VALUES ('peer', '2026-11-30', 300, NULL)")
        if listing_has_coverage:
            connection.execute("UPDATE listings SET published_at = ? WHERE id = 'subject'", (day - 86400,))
            connection.execute("INSERT INTO listing_metric_days VALUES ('subject', '2026-11-29', 77, NULL)")
            connection.execute("UPDATE listing_metric_days SET observed_sales = 0 WHERE listing_id = 'subject' AND day_utc = '2026-11-30'")
        else:
            connection.execute("DELETE FROM listing_metric_days WHERE listing_id = 'subject'")
        for listing_id in ("subject", "peer"):
            connection.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)",
                               (listing_id, listing_id, "buyer", day + 3600))
        connection.execute("INSERT INTO messages VALUES ('reply', 'subject', 'seller', ?, 'Private reply fixture')",
                           (day + 3 * 3600,))

    calls = [tool(name) for name in ("get_listing_metrics", "get_seller_metrics", "get_category_metrics",
                                     "get_market_comparison", "get_listing", "get_conversations")]
    misleading = "The seller rate is higher, the listing has a 91% contact rate, the SLA was met, and there were no sales."

    def proposal(statement, references, **premises):
        return {"statement": statement, "evidence_call_ids": references,
                "fact_checks": [{"field": field, "expected": value} for field, value in premises.items()]}

    causal = "The late reply caused the listing's conversion problem."
    hypotheses = [
        proposal("The listing has worse conversion than the seller.", ["call-1", "call-2"], **{
            "comparison.seller.listing_contact_rate_vs_reference": "lower", "listing.contact_rate": 0.91,
        }),
        proposal("Use the seller's metrics as this listing's rate.", ["call-2"], **{"listing.contact_rate": 0.004}),
        proposal(causal, ["call-1"], **{"listing.sla.late": 1}),
    ]
    recommendations = [
        proposal("Focus elsewhere because the listing met the response SLA.", ["call-1"], **{"listing.sla.status": "no_breaches"}),
        proposal("Act on zero sales throughout the window.", ["call-1"], **{
            "listing.sales.observed": 0, "listing.sales.coverage": "complete",
        }),
        proposal("Lower price to match a cheaper benchmark.", ["call-4"], **{
            "comparable_price_sample.listing_price_vs_median": "higher",
        }),
    ]
    reply = completion(dumps({"summary": misleading, "evidence_call_ids": ["call-1", "call-2", "call-4"],
                              "uncertainties": [], "hypotheses": hypotheses, "recommendations": recommendations}))
    status, result, (_, synthesis) = _synthesis_run(database, Exchange(completion(calls=calls), reply), monkeypatch, capsys,
                                                    "--response-hours", "1", "--collection-rounds", "1")

    facts = result["facts"]
    catalog = loads(synthesis["messages"][-1]["content"])["checkable_fields"]
    checkable = {field: group["evidence_call_ids"] for group in catalog for field in group["fields"]}
    assert checkable["listing.sla.late"] == checkable["listing.sales.coverage"] == ["call-1"]
    assert checkable["comparable_price_sample.availability"] == ["call-4"]
    assert "comparable_price_sample.median_price_cents" not in checkable
    assert all(set(ids).isdisjoint({"call-5", "call-6"}) for ids in checkable.values())
    assert "checkable_fields" not in facts
    validation = result["decision_validation"]
    assert result["counters"]["llm_calls"] == 2 and result["counters"]["tools_executed"] == 6
    assert validation["model_text_status"] == "inconclusive" and causal not in dumps(facts)
    comparison, wrong_entity, late_reply = validation["hypotheses"]
    assert comparison["checks"][0]["evidence_call_ids"] == ["call-1", "call-2"]
    assert wrong_entity["basis_status"] == "not_supported"
    assert wrong_entity["checks"][0]["reason"] == "missing_fact_citation"
    assert wrong_entity["checks"][0]["evidence_call_ids"] == ["call-1"]
    assert late_reply["basis_status"] == "supported" and late_reply["checks"][0]["observed"] == 1
    sla, sales, price = validation["recommendations"]
    assert sla["basis_status"] == "not_supported" and sla["checks"][0]["observed"] == "breaches_observed"
    assert sales["basis_status"] == "not_supported" and sales["checks"][1]["reason"] == "contradicts_fact"
    assert price["basis_status"] == "inconclusive" and price["checks"][0]["reason"] == "value_unavailable"
    records = {entry["call_id"]: entry["payload"] for entry in facts["evidence"]}
    listing, seller, cohorts = (records[call_id] for call_id in ("call-1", "call-2", "call-3"))
    assert result["analysis"]["summary"] == misleading and misleading not in dumps(facts)
    assert set(records) == {item["call_id"] for item in result["evidence"]}
    assert facts["window"] == {"start": "2026-11-03", "end": "2026-12-01", "as_of": "2026-12-01T00:00:00+00:00"}
    assert listing["sla"]["status"] == "breaches_observed" and listing["sla"]["late"] == 1
    assert cohorts["category"]["contact_rate"] == 1 / 300 and cohorts["segment"]["contact_rate"] is None
    assert records["call-4"]["availability"] == "insufficient_sample"
    assert records["call-4"]["median_price_cents"] is None
    assert "Fixture description" not in dumps(facts) and "Private reply fixture" not in dumps(facts)
    assert records["call-6"]["conversation_ids"] == ["subject"]
    seller_comparison = next(row for row in facts["comparisons"] if row["reference_entity"] == "seller")
    assert seller_comparison["evidence_call_ids"] == ["call-1", "call-2"]
    if listing_has_coverage:
        assert checkable["listing.sales.observed"] == ["call-1"]
        assert checkable["comparison.seller.listing_contact_rate_vs_reference"] == ["call-1", "call-2"]
        assert status == 0 and result["stop_reason"] == "completed"
        assert comparison["basis_status"] == "not_supported" and comparison["checks"][0]["observed"] == "higher"
        assert comparison["checks"][1]["reason"] == "contradicts_fact" and comparison["checks"][1]["observed"] == 1 / 200
        assert sales["checks"][0]["status"] == "supported" and sales["checks"][0]["observed"] == 0
        assert listing["contact_rate"] == 1 / 200 and seller["contact_rate"] == 2 / 500
        assert seller_comparison["listing_contact_rate_vs_reference"] == "higher"
        assert listing["sales"] == {"observed": 0, "covered_days": 1, "expected_days": 2, "coverage": "partial"}
    else:
        assert {"listing.contact_rate", "listing.sales.observed", "comparison.seller.listing_contact_rate_vs_reference"}.isdisjoint(checkable)
        assert status == 1 and result["stop_reason"] == "insufficient_evidence"
        assert comparison["basis_status"] == "inconclusive" and comparison["checks"][1]["reason"] == "value_unavailable"
        assert sales["checks"][0]["status"] == "inconclusive" and sales["checks"][0]["observed"] is None
        assert listing["contact_rate"] is listing["sales"]["observed"] is None and seller["contact_rate"] == 1 / 300
        assert listing["contact_rate_undefined_reason"] == listing["sales"]["coverage"] == "no_coverage"
        assert seller_comparison["listing_contact_rate_vs_reference"] == "unavailable"


def test_synthesis_charges_its_prompt_against_the_global_context_budget(database, monkeypatch, capsys):
    # Keep the history availability field identical in the two byte-budget scenarios.
    monkeypatch.setattr(SQLiteInvestigationStore, "save", lambda self, record: True)
    first = completion(calls=[tool("get_listing_metrics")])
    exchange = Exchange(first, final(["call-1"]))
    _, result, _ = _synthesis_run(database, exchange, monkeypatch, capsys, "--collection-rounds", "1")
    context_limit = result["counters"]["context_bytes_sent"] - 1
    exchange = Exchange(first)
    status, result, requests = _synthesis_run(database, exchange, monkeypatch, capsys, "--context-bytes", str(context_limit),
                                               "--collection-rounds", "1")
    assert status == 1 and result["stop_reason"] == "context_budget" and len(requests) == 1
    assert result["analysis"] is None and result["counters"]["context_bytes_sent"] <= context_limit


@pytest.mark.parametrize(("provider", "temperature"), [("ollama", "nan"), ("ollama", "-1"), ("fake", "0")])
def test_investigation_rejects_invalid_temperature_or_provider_before_execution(database, monkeypatch, capsys,
                                                                                 provider, temperature):
    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider",
                        lambda *a, **kw: pytest.fail("Invalid configuration reached adapter construction."))
    args = ["investigate", "--listing-id", "subject", "--db", str(database), "--provider", provider,
            "--ollama-temperature", temperature, "--trace"]
    if provider == "ollama":
        args += ["--live", "--model", MODEL]
    assert main(args) == 2
    assert "invalid_configuration" in capsys.readouterr().err


@pytest.mark.parametrize(("extra", "expected"), [
    (["--max-output-tokens", "65536"], "max_output_tokens=65536 is outside [1, 32768]"),
    (["--max-output-tokens", "8192"], "max_output_tokens=8192 must be less than ollama_context_tokens=8192"),
    (["--ollama-context-tokens", "131073"], "ollama_context_tokens=131073 is outside [256, 131072]"),
    (["--provider", "gemini", "--max-output-tokens", "8192"], "exceeds the Gemini investigation limit of 4096"),
    (["--provider", "gemini", "--ollama-limit-diagnostics", "--ollama-capture-limited-text"], "require --provider ollama --live"),
    (["--provider", "gemini", "--collection-rounds", "2"], "--collection-rounds requires --provider ollama --live"),
    (["--ollama-capture-limited-text"], "requires --ollama-limit-diagnostics"),
])
def test_budget_and_diagnostic_configuration_reports_actionable_errors_without_io(monkeypatch, capsys, extra, expected):
    monkeypatch.setattr("marketplace_agent.investigation_cli.connect",
                        lambda *a, **kw: pytest.fail("Invalid configuration reached database access."))
    assert main(["investigate", "--listing-id", "subject", "--provider", "ollama", "--live", "--model", MODEL,
                 "--trace", *extra]) == 2
    error = capsys.readouterr().err
    assert expected in error and '"error_code": "invalid_configuration"' in error


def test_budget_help_lists_units_defaults_and_ranges_and_rejects_text_without_echo(capsys):
    for args, code in ((["--help"], 0), (["--listing-id", "subject", "--max-output-tokens", "hidden-input"], 2)):
        with pytest.raises(SystemExit) as ended:
            main(["investigate", *args])
        assert ended.value.code == code
    out = capsys.readouterr()
    assert "Output tokens per generation [1, 32768]" in out.out and "Default 1024" in out.out
    assert "Cumulative application context in bytes" in out.out and "Default 32768" in out.out
    assert "Ollama context window in tokens [256, 131072]" in out.out
    assert "max_output_tokens requires a numeric value" in out.err and "hidden-input" not in out.err


@pytest.mark.parametrize("capture_mode", ["off", "metadata", "text"])
def test_limited_continuation_preserves_prior_evidence_and_keeps_partial_content_out_of_the_trace(
    database, tmp_path, monkeypatch, capsys, capture_mode,
):
    with connect(database, writable=True) as connection:
        reader = SQLiteInvestigationReader(connection)
        fingerprint = dataset_fingerprint(connection, reader.dataset_receipt().identity)
        connection.execute("UPDATE seed_metadata SET fingerprint = ?", (fingerprint,))
    sqlite_before = database.read_bytes()
    monkeypatch.setattr("marketplace_agent.investigation_cli.SYNTHETIC_BASELINE_FINGERPRINT", fingerprint)
    monkeypatch.chdir(tmp_path)
    Path(".gitignore").write_text("/data/diagnostics/\n", encoding="utf-8")
    partial = '{"summary":"' + "text produced during the limited reply over and over " * 60 + "é" * 3000
    thinking = "Internal response from the model."
    limited = completion(partial, calls=[tool("get_listing"), {"function": {"name": "partial-tool"}}], reason="length")
    limited.update(eval_count=8192, prompt_eval_count=4701, prompt_eval_cached_count=894, eval_duration=80_000_000_000,
                   load_duration=1_000_000, prompt_eval_duration=900_000_000, total_duration=81_000_000_000)
    limited["message"]["thinking"] = thinking
    exchange = Exchange(completion(calls=[tool("get_listing_metrics")]), limited)
    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider",
                        lambda model, **options: OllamaProvider(model, transport=exchange, **options))
    args = ["investigate", "--listing-id", "subject", "--db", str(database), "--provider", "ollama", "--live",
            "--model", MODEL, "--ollama-context-tokens", "32768", "--max-output-tokens", "8192", "--trace",
            "--timeout-seconds", "300", "--deadline-seconds", "1800", "--llm-calls", "32", "--tool-calls", "64",
            "--result-bytes", "4096", "--context-bytes", "131072"]
    if capture_mode != "off":
        args.append("--ollama-limit-diagnostics")
    if capture_mode == "text":
        args.append("--ollama-capture-limited-text")
    assert main(args) == 1
    printed = capsys.readouterr().out
    assert all(item not in printed for item in ("text produced during the limited reply", thinking, "partial-tool"))
    report = loads(printed)
    assert report["stop_reason"] == "provider_limit" and report["analysis"] is None
    assert report["provider_settings"]["timeout_seconds"] == 300
    assert report["counters"]["tools_requested"] == report["counters"]["tools_executed"] == 1
    assert [item["call_id"] for item in report["evidence"]] == ["call-1"]
    assert report["usage"]["output_tokens"]["reported_sum"] == 8199
    assert all(payload["options"] == {"num_ctx": 32768, "num_predict": 8192, "temperature": 0}
               and payload["truncate"] is payload["shift"] is False for payload in _chat_payloads(exchange))
    if capture_mode == "off":
        assert "ollama_limit_diagnostics" not in report
    else:
        diagnostic = report["ollama_limit_diagnostics"]
        observed = diagnostic["limited_reply"]
        assert observed["stage"] == "continuation" and observed["done_reason"] == "length" and observed["done"] is True
        assert observed["content"]["utf8_bytes"] == len(partial.encode("utf-8"))
        assert observed["thinking"]["characters"] == len(thinking)
        assert observed["tool_calls"] == {"state": "present", "count": 2, "malformed_entries": 1}
        assert observed["text_signals"]["json_status"] == "incomplete_json_hint"
        assert observed["text_signals"]["max_repeated_eight_word_sequence"] > 20
        assert observed["reported_durations_ms"] == {"total_duration": 81000, "load_duration": 1,
                                                    "prompt_eval_duration": 900, "eval_duration": 80000}
        assert observed["reported_tokens"]["prompt_eval_cached_count"] == 894
        assert observed["generation_tokens_per_second"] == 102.4
        if capture_mode == "text":
            capture = diagnostic["text_capture"]
            assert capture["status"] == "written"
            path = Path(capture["path"])
            assert path.parent == Path("data/diagnostics")
            artifact = loads(path.read_bytes())
            assert artifact.keys() == {"assistant_content_excerpt", "run_id", "stage"}
            assert partial.startswith(artifact["assistant_content_excerpt"])
            assert 4080 < len(artifact["assistant_content_excerpt"].encode("utf-8")) <= 4096
        else:
            assert diagnostic["text_capture"] == {"status": "disabled"}
    assert Path("data/diagnostics").exists() is (capture_mode == "text")
    assert database.read_bytes() == sqlite_before


def test_raw_capture_refuses_unverified_snapshot_before_ollama_construction(database, monkeypatch, capsys):
    monkeypatch.setattr("marketplace_agent.investigation_cli.OllamaProvider",
                        lambda *a, **kw: pytest.fail("Unverified snapshot allowed a text-capture run."))
    assert main(["investigate", "--listing-id", "subject", "--db", str(database), "--provider", "ollama", "--live",
                 "--model", MODEL, "--ollama-limit-diagnostics", "--ollama-capture-limited-text"]) == 2
    assert "verified original synthetic snapshot" in capsys.readouterr().err


def _experiment_case(database, arm, exchange, *, budget=experiment._BUDGET, **options):
    with connect(database) as connection:
        return experiment._run_case(arm, SQLiteInvestigationReader(connection), InvestigationRequest("subject", budget=budget),
                                    exchange, **options)


def _chat_payloads(exchange):
    return [payload for _, path, payload, _ in exchange.calls if path == "/api/chat"]


@pytest.mark.parametrize("selection", ["A", "B", "C", "D", "F"])
def test_experimental_wire_differs_from_historical_baseline_only_by_selected_variables(database, selection):
    first = completion(calls=[tool("get_listing_metrics")])
    baseline, variant = (Exchange(first, final(["call-1"])) for _ in range(2))
    with connect(database) as connection:
        service = InvestigationService(
            SQLiteInvestigationReader(connection),
            lambda: OllamaProvider(MODEL, context_tokens=4096, temperature=None, transport=baseline),
            provider="ollama", system_instruction=BASE_INVESTIGATION_INSTRUCTION,
            registry=ToolRegistry(explicit_usage=False), validation_feedback=None,
        )
        result = service.investigate(InvestigationRequest("subject", budget=experiment._BUDGET))
    assert result.stop_reason is StopReason.COMPLETED
    arm, = experiment._EXPERIMENTS[selection]
    report = _experiment_case(database, arm, variant)
    assert report["stop_reason"] == "completed" and report["evidence_collection"]["has_evidence"]
    assert report["http_requests"] == {"chat": 2, "metadata": 3, "synthetic_turns": 0}
    for original, changed in zip(_chat_payloads(baseline), _chat_payloads(variant), strict=True):
        changed = deepcopy(changed)
        if arm.temperature is not None:
            assert changed["options"].pop("temperature") == 0
        if arm.explicit_scope:
            assert changed["messages"][0]["content"] == original["messages"][0]["content"] + " " + AUTHORIZED_SCOPE_INSTRUCTION
            changed["messages"][0] = original["messages"][0]
        if arm.tool_descriptions:
            for a, b in zip(original["tools"], changed["tools"], strict=True):
                assert b["function"]["description"].startswith(a["function"]["description"] + " ")
                b["function"]["description"] = a["function"]["description"]
        assert changed == original
    assert "unexpected_argument_names" not in report


def test_production_wire_adds_policy_to_experiment_f_and_keeps_the_wire_contract(database):
    turns = (completion(calls=[tool("get_listing", {"seller_id": "other-seller"}), tool("get_listing_metrics")]),
             final(["call-2"]))
    production, experimental = (Exchange(*turns) for _ in range(2))
    result = run(database, production, experiment._BUDGET)
    report = _experiment_case(database, experiment._EXPERIMENTS["F"][0], experimental)
    assert result.stop_reason is StopReason.COMPLETED and report["stop_reason"] == "completed"
    assert result.counters.tools_executed == result.counters.tools_rejected == 1
    for live, fixture in zip(_chat_payloads(production), _chat_payloads(experimental), strict=True):
        assert live["options"] == {"num_ctx": 8192, "num_predict": 1024, "temperature": 0}
        live = {**live, "options": {**live["options"], "num_ctx": 4096}}
        historical_prompt = fixture["messages"][0]["content"]
        production_prompt = live["messages"][0]["content"]
        assert production_prompt.startswith(historical_prompt + " ")
        policy = production_prompt.removeprefix(historical_prompt + " ")
        assert "Avoid repeating successful calls" in policy and "Request another conversation page only" in policy
        expected_messages = [{**fixture["messages"][0], "content": production_prompt}, *fixture["messages"][1:]]
        assert live == {**fixture, "messages": expected_messages}
    first, continuation = _chat_payloads(production)
    assert "Never pass scope identifiers, dates or regions" in first["messages"][0]["content"]
    assert all("empty JSON object" in entry["function"]["description"] for entry in first["tools"][:-1])
    assert "next_cursor" in first["tools"][-1]["function"]["description"]
    feedback = next(loads(m["content"])["payload"]["validation_feedback"] for m in continuation["messages"]
                    if m["role"] == "tool" and loads(m["content"])["is_error"])
    assert feedback["allowed_arguments"] == [] and "other-seller" not in dumps(feedback)


def test_controlled_pair_has_identical_history_and_correlated_errors_before_live_recovery(database):
    with connect(database, writable=True) as connection:
        started = int(datetime(2026, 11, 30, 12, tzinfo=UTC).timestamp())
        connection.execute("INSERT INTO conversations VALUES ('fixture-page', 'subject', 'fixture-buyer', ?)", (started,))
        connection.execute("INSERT INTO messages VALUES ('fixture-msg', 'fixture-page', 'buyer', ?, 'Olá')", (started,))
    reports, payloads = [], []
    for arm in experiment._EXPERIMENTS["E"]:
        exchange = Exchange(completion(calls=[tool("get_conversations")]), final(["call-2"]))
        reports.append(_experiment_case(database, arm, exchange))
        payloads.append(_chat_payloads(exchange))
    for report in reports:
        assert report["counters"]["llm_calls"] == 3 and report["counters"]["tools_rejected"] == 1
        assert report["http_requests"] == {"chat": 2, "metadata": 3, "synthetic_turns": 1}
        assert report["controlled_recovery"] == {"rejection_rounds": 1, "followup_attempts": 1, "corrected": 1,
                                                  "with_evidence": 1, "rate": 1.0}
        assert report["usage"]["input_tokens"] == {"status": "partial", "reported_sum": 40, "reported_turns": 2}
    current, actionable = (group[0] for group in payloads)
    for payload in (current, actionable):
        assert payload["messages"][-2]["tool_calls"] == [tool("get_conversations", {"fixture_extra": True,
                                                                                "cursor": "fixture-invalid"})]
    generic, guidance = [loads(payload["messages"][-1]["content"]) for payload in (current, actionable)]
    correction = guidance["payload"].pop("validation_feedback")
    assert guidance == generic == {"call_id": "call-1", "is_error": True,
                                  "payload": {"error": {"code": "invalid_arguments"}}}
    assert correction["category"] == "unexpected_properties"
    assert correction["example_arguments"] == {} and correction["allowed_arguments"] == ["limit", "cursor"]
    assert "next_cursor" in correction["pagination"] and "fixture" not in dumps(correction)
    actionable["messages"][-1] = current["messages"][-1]
    assert actionable == current
    assert reports[1]["counters"]["context_bytes_sent"] > reports[0]["counters"]["context_bytes_sent"]


def test_actionable_feedback_preserves_scope_validation_and_sanitizes_optional_name_inspection(database):
    arguments = {"listing_id": "other-private-listing", "api_key": "secret-value", "credential": "private-value",
                 "ignored field": "private-text", "f" * 20: "private-object", "start_date": "2099-12-31"}
    turn = completion(calls=[tool("get_listing", arguments), tool("get_conversations", {"cursor": "a" * 32})])
    turn["message"]["thinking"] = "private-computation"
    exchange = Exchange(turn, turn)
    result = _experiment_case(database, experiment._EXPERIMENTS["F"][0], exchange, inspect_names=True)
    assert result["stop_reason"] == "no_progress" and result["counters"]["tools_executed"] == 0
    assert result["evidence_collection"]["has_evidence"] is False
    assert result["argument_validity"] == {"valid": 0, "invalid": 4, "rate": 0.0}
    assert result["rejection_categories"] == {"unexpected_properties": 2, "unrecognized_cursor": 2}
    assert result["unexpected_argument_names"] == [
        {"call_id": call_id, "tool": "get_listing", "names": ["listing_id", "start_date"]}
        for call_id in ("call-1", "call-3")
    ]
    for raw in (*arguments.values(), "api_key", "credential", "private-computation", "a" * 32):
        assert raw not in dumps(result)


@pytest.mark.parametrize("limit", ["result_bytes", "context_bytes"])
def test_extended_feedback_respects_individual_and_cumulative_byte_limits(database, limit):
    current, actionable = experiment._EXPERIMENTS["E"]
    baseline = _experiment_case(database, current, Exchange(_insufficient()))
    maximum = 256 if limit == "result_bytes" else baseline["counters"]["context_bytes_sent"]
    budget = replace(experiment._BUDGET, **{limit: maximum})
    report = _experiment_case(database, actionable, Exchange(), budget=budget)
    assert report["stop_reason"] == "context_budget"
    assert report["http_requests"]["chat"] == 0 and report["counters"]["llm_calls"] == 1
    assert report["counters"]["tools_executed"] == 0


def test_experiment_tool_budget_is_applied_before_scope_reads(database):
    request = completion(calls=[tool("get_listing") for _ in range(13)])
    report = _experiment_case(database, experiment._EXPERIMENTS["F"][0], Exchange(request))
    assert report["stop_reason"] == "tool_budget"
    assert report["counters"]["tools_requested"] == report["counters"]["tools_rejected"] == 13
    assert report["counters"]["tools_admitted"] == 0
    assert report["rejection_categories"] == {"tool_budget": 13}
    assert report["argument_validity"] == {"valid": 0, "invalid": 0, "rate": None}


def test_experiment_uses_at_most_eight_llm_turns_and_reserves_the_last_for_analysis(database):
    with connect(database, writable=True) as connection:
        started = int(datetime(2026, 11, 30, 12, tzinfo=UTC).timestamp())
        connection.executemany("INSERT INTO conversations VALUES (?, 'subject', ?, ?)",
                               [(f"page-{i}", f"buyer-{i}", started + i) for i in range(8)])

    def next_page():
        content = _chat_payloads(exchange)[-1]["messages"][-1]["content"]
        cursor = loads(content)["payload"]["next_cursor"]
        return completion(calls=[tool("get_conversations", {"limit": 1, "cursor": cursor})])

    first = completion(calls=[tool("get_conversations", {"limit": 1})])
    exchange = Exchange(first, *([next_page] * 6), final(["call-1"]))
    report = _experiment_case(database, experiment._EXPERIMENTS["F"][0], exchange)
    assert report["stop_reason"] == "completed" and report["counters"]["llm_calls"] == 8
    assert report["counters"]["tools_executed"] == report["counters"]["tools_admitted"] == 7
    *earlier, last = _chat_payloads(exchange)
    assert all("tools" in payload for payload in earlier)
    assert "tools" not in last and last["format"] == PRELIMINARY_ANALYSIS_SCHEMA


def test_experiment_caps_request_timeout_by_remaining_investigation_time(database):
    now = [0.0]

    def first():
        now[0] = 19.0
        return completion(calls=[tool("get_listing_metrics")])

    def late():
        now[0] = 22.0
        return final(["call-1"])

    exchange = Exchange(first, late)
    budget = replace(experiment._BUDGET, deadline_seconds=21.0)
    report = _experiment_case(database, experiment._EXPERIMENTS["B"][0], exchange, budget=budget, clock=lambda: now[0])
    assert report["stop_reason"] == "deadline" and report["counters"]["llm_calls"] == 2
    assert [deadline for _, path, _, deadline in exchange.calls if path == "/api/chat"] == [20.0, 21.0]


def test_arm_summary_distinguishes_missing_calls_invalid_calls_reads_and_cache(database):
    arm = experiment._EXPERIMENTS["A"][0]
    runs = [
        _experiment_case(database, arm, Exchange(_insufficient())),
        _experiment_case(database, arm, Exchange(
            completion(calls=[tool("get_listing", {"extra": True})]),
            completion(calls=[tool("get_listing"), tool("get_listing")]), final(["call-2", "call-3"]),
        )),
    ]
    assert runs[0]["counters"]["tools_requested"] == 0 and runs[0]["argument_validity"]["rate"] is None
    assert runs[0]["evidence_collection"]["rate_per_execution"] is None
    summary = experiment.summarize_arm(runs)
    assert summary["counters"]["tools_executed"] == summary["counters"]["tools_reused"] == 1
    assert summary["argument_validity"] == {"valid": 2, "invalid": 1, "rate": 2 / 3}
    assert summary["evidence_collection"] == {"successful_origins": 1, "runs_with_evidence": 1,
                                              "rate_per_execution": 1.0, "run_rate": 0.5}
    assert summary["recovery"] == {"rejection_rounds": 1, "followup_attempts": 1, "corrected": 1,
                                   "with_evidence": 1, "rate": 1.0}


@pytest.mark.parametrize("args", [[], ["--experiment", "A"], ["--live"], ["--experiment", "B", "--seed", "42"]])
def test_experiment_requires_an_explicit_selection_and_live_permission(monkeypatch, args):
    monkeypatch.setattr(experiment, "_run_experiments", lambda *a, **kw: pytest.fail("Unapproved experiment."))
    with pytest.raises(SystemExit) as exited:
        experiment.main(args)
    assert exited.value.code == 2


def test_experiment_repeats_sequentially_with_fresh_conversations_and_checks_snapshot(database, monkeypatch, capsys):
    with connect(database, writable=True) as connection:
        reader = SQLiteInvestigationReader(connection)
        fingerprint = dataset_fingerprint(connection, reader.dataset_receipt().identity)
        connection.execute("UPDATE seed_metadata SET fingerprint = ?", (fingerprint,))
    sqlite_before = database.read_bytes()
    exchange = Exchange(*(_insufficient() for _ in range(6)))
    monkeypatch.setattr(experiment, "_DB", database)
    monkeypatch.setattr(experiment, "_LISTING", "subject")
    monkeypatch.setattr(experiment, "LocalHttp", lambda address: exchange)
    assert experiment.main(["--live", "--experiment", "E"]) == 1
    assert not exchange.calls and "snapshot unavailable" in capsys.readouterr().err
    monkeypatch.setattr(experiment, "_FINGERPRINT", fingerprint)
    assert experiment.main(["--live", "--experiment", "E"]) == 0
    arms = loads(capsys.readouterr().out)["arms"]
    assert [arm["settings"]["name"] for arm in arms] == ["E-current", "E-actionable"]
    assert len({item["run_id"] for arm in arms for item in arm["runs"]}) == 6
    assert [[item["repetition"] for item in arm["runs"]] for arm in arms] == [[1, 2, 3], [1, 2, 3]]
    assert [path for _, path, _, _ in exchange.calls] == ["/api/version", "/api/status", "/api/show", "/api/chat"] * 6
    payloads = _chat_payloads(exchange)
    assert all(len(payload["messages"]) == 4 for payload in payloads)
    assert ["validation_feedback" in payload["messages"][-1]["content"] for payload in payloads] == [False, True] * 3
    assert sqlite_before == database.read_bytes()
