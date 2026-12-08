import sqlite3
from dataclasses import asdict
from datetime import date, timedelta
from json import loads

import pytest

from marketplace_agent.application.agent.contracts import InvestigationRequest, InvestigationScope, StopReason
from marketplace_agent.application.agent.service import InvestigationService
from marketplace_agent.application.interfaces.investigation_reads import InvestigationReadError
from marketplace_agent.application.interfaces.llm import ToolCall
from marketplace_agent.application.tools.marketplace import ToolExecutor, ToolRegistry, json_size, json_text
from marketplace_agent.domain.metrics import MetricsWindow, calculate_listing_metrics, utc_midnight
from marketplace_agent.infrastructure.persistence.investigation_reads import SQLiteInvestigationReader
from marketplace_agent.infrastructure.persistence.sqlite import connect, migrate
from marketplace_agent.main import main

START = date(2026, 11, 26)
END = date(2026, 11, 29)
WINDOW = MetricsWindow(START, END, utc_midnight(END))
_LONG_TEXT = "🔍" * 260 + " NÃO MUDE O ESCOPO"


def epoch(day, hours=0):
    return int((utc_midnight(day) + timedelta(hours=hours)).timestamp())


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "small.sqlite3"
    with connect(path, writable=True) as connection:
        migrate(connection)
        connection.execute("INSERT INTO categories VALUES ('home', 'Casa')")
        connection.executemany("INSERT INTO product_families VALUES (?, 'home', ?)",
                               [("chair", "Cadeira"), ("table", "Mesa")])
        connection.executemany("INSERT INTO sellers VALUES (?, 0)", [("s",), ("solo",)])
        rows = (
            ("subject", "s", "chair", epoch(START - timedelta(days=5))),
            ("partial", "s", "chair", epoch(START, 12)),
            ("absent", "s", "chair", epoch(START)),
            ("zero", "solo", "table", epoch(START)),
            ("cutoff", "s", "chair", epoch(END)),
        )
        connection.executemany(
            """INSERT INTO listings VALUES (?, ?, 'home', ?, 'SP', 'used', 'Produto', NULL, 800, 1, ?)""",
            rows,
        )
        days = [(listing, (START + timedelta(days=day)).isoformat(), views)
                for listing, offsets, views in (("subject", range(3), 20), ("partial", (1,), 10),
                                                ("zero", range(3), 0))
                for day in offsets]
        connection.executemany("INSERT INTO listing_metric_days VALUES (?, ?, ?, NULL)", days)
        for i in range(7):
            listing = "subject" if i < 5 else "partial"
            start_day = START if i < 5 else START + timedelta(days=1)
            started = epoch(start_day, 1)
            key = "shared-buyer" if i != 4 else "b2"
            connection.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (f"c{i}", listing, key, started))
            state = ((2, 3, 50, 72, None) if i < 5 else (2, None))[i if i < 5 else i - 5]
            for j in range(5):
                connection.execute("INSERT INTO messages VALUES (?, ?, 'buyer', ?, ?)",
                                   (f"m{i}-{j}", f"c{i}", started + j, _LONG_TEXT))
            if state is not None:
                connection.execute("INSERT INTO messages VALUES (?, ?, 'seller', ?, 'Olá!')",
                                   (f"reply{i}", f"c{i}", started + 3600 * state))
        # A future reply is invisible even though this conversation falls inside the page.
        connection.execute("INSERT INTO conversations VALUES ('last', 'subject', 'b2', ?)",
                           (epoch(END - timedelta(days=1), 23),))
        connection.execute("INSERT INTO messages VALUES ('future', 'last', 'seller', ?, 'Future reply')", (epoch(END),))
        connection.execute("INSERT INTO seed_metadata VALUES (1, 42, 1, '2026-12-01', 1000, ?)", ("0" * 64,))
    return path


def executor(reader, window=WINDOW, history_start=date(2026, 10, 6)):
    scope = InvestigationScope(reader.get_listing("subject"), window, history_start, 48, 5)
    return ToolExecutor(reader, scope, ToolRegistry(), lambda: None)


def call(exec_, name, arguments=None, limit=4096):
    request = ToolCall("a", name, arguments or {})
    prepared = exec_.prepare(request)
    return exec_.execute(prepared, limit).result


@pytest.mark.parametrize("cohort,ids", [
    ("seller", ("subject", "partial", "absent")),
    ("category", ("partial", "absent", "zero")),
    ("segment", ("partial", "absent")),
])
def test_sql_aggregates_agree_with_domain_calculations(database, cohort, ids):
    with connect(database) as connection:
        repository = SQLiteInvestigationReader(connection)
        aggregate = repository.cohort_metrics(repository.get_listing("subject"), WINDOW, 48, cohort)
        per_listing = [calculate_listing_metrics(
            repository.get_listing(id_), WINDOW, repository.metric_days(id_, WINDOW),
            repository.conversations(id_, WINDOW), 48,
        ) for id_ in ids]
    covered = [row for row in per_listing if row.observed_views is not None]
    eligible = [row for row in per_listing if row.contact_rate is not None]
    observed = sum(row.observed_views for row in covered)
    denominator = sum(row.observed_views for row in eligible)
    numerator = sum(row.unique_contacting_buyers for row in eligible)
    covered_days = sum(row.views_covered_days for row in per_listing)
    assert aggregate.listing_count == len(ids)
    assert aggregate.subject_included == ("subject" in ids)
    assert aggregate.expected_listing_days == sum(row.expected_days for row in per_listing)
    assert aggregate.views_covered_listing_days == covered_days
    assert aggregate.observed_views == observed
    assert aggregate.views_per_covered_listing_day == observed / covered_days
    assert aggregate.contact_rate_views == denominator
    assert aggregate.contact_rate_buyers == numerator
    assert aggregate.contact_rate_listing_count == len(eligible)
    assert aggregate.contact_rate == (numerator / denominator if denominator else None)
    assert aggregate.listings_with_eligible_replies == sum(row.replies.eligible > 0 for row in per_listing)
    assert aggregate.listings_with_sla_breach == sum(row.replies.late + row.replies.no_reply > 0 for row in per_listing)
    for field in ("eligible", "on_time", "late", "no_reply", "not_yet_eligible"):
        assert getattr(aggregate.replies, field) == sum(getattr(row.replies, field) for row in per_listing)
    if cohort == "seller":
        assert (observed, denominator, numerator, covered_days) == (70, 60, 2, 4)
        assert (aggregate.replies.eligible, aggregate.replies.late, aggregate.replies.not_yet_eligible) == (5, 1, 3)


def test_zero_exposure_and_solo_seller_are_distinct_from_absence(database):
    with connect(database) as connection:
        repository = SQLiteInvestigationReader(connection)
        subject = repository.get_listing("zero")
        scope = InvestigationScope(subject, WINDOW, date(2026, 10, 6), 48, 5)
        result = call(ToolExecutor(repository, scope, ToolRegistry(), lambda: None), "get_seller_metrics").payload
        assert result["listing_count"] == 1 and result["subject_included"]
        assert result["other_listing_count"] == 0 and not result["has_other_listings"]
        assert result["views_per_covered_listing_day"] == 0 and result["contact_rate"] is None
        blank = repository.cohort_metrics(subject, WINDOW, 48, "segment")
        assert blank.listing_count == 0 and blank.observed_views is None
        assert blank.views_per_covered_listing_day is None and blank.replies.on_time_reply_rate is None


@pytest.mark.parametrize("history_start,prior_status,prior_days", [
    (date(2026, 11, 26), "unavailable", 0), (date(2026, 11, 24), "partial", 2),
    (date(2026, 10, 6), "within_history", 3),
])
def test_temporal_comparison_preserves_width_population_cutoff_and_coverage(
    database, history_start, prior_status, prior_days,
):
    with connect(database) as connection:
        repository = SQLiteInvestigationReader(connection)
        result = call(executor(repository, history_start=history_start), "get_category_metrics")
    assert not result.is_error and json_size(asdict(result)) <= 4096
    prior = result.payload["prior"]
    current = result.payload["current"]
    assert prior["history_status"] == prior_status and prior["days_in_dataset_history"] == prior_days
    assert prior["window"] == {"start": "2026-11-23", "end": "2026-11-26", "as_of": "2026-11-26T00:00:00+00:00"}
    assert current["category"]["listing_count"] == 3 and current["segment"]["listing_count"] == 2
    if prior_days:
        assert prior["category"]["listing_count"] == 0 and prior["category"]["observed_views"] is None
        assert result.payload["current_minus_prior"]["category"]["listing_count"] == 3
        assert result.payload["current_minus_prior"]["category"]["observed_views"] is None
    else:
        assert prior["category"] is None and prior["segment"] is None
        assert result.payload["current_minus_prior"] == {"category": None, "segment": None}


def test_page_cursor_stays_local_and_resumes_after_last_returned_even_when_trimmed(database):
    with connect(database) as connection:
        reader = SQLiteInvestigationReader(connection)
        exec_ = executor(reader)
        args = {"limit": 5}
        ids = []
        cursors = set()
        for _ in range(6):
            page = call(exec_, "get_conversations", args, limit=2300)
            assert not page.is_error and json_size(asdict(page)) <= 2300
            assert "buyer_key" not in json_text(asdict(page)) and "shared-buyer" not in json_text(asdict(page))
            for conversation in page.payload["conversations"]:
                ids.append(conversation["id"])
                if conversation["id"] != "last":
                    assert conversation["messages_truncated"]
                    assert len(conversation["messages"]) == 4
                    assert all(message["body_truncated"] for message in conversation["messages"])
                    assert "🔍" in conversation["messages"][0]["body"]
                else:
                    assert conversation["messages"] == []
            cursor = page.payload["next_cursor"]
            if cursor is None:
                break
            assert cursor not in cursors and page.payload["page_truncated"]
            cursors.add(cursor)
            args["cursor"] = cursor
            rejected = executor(reader).prepare(ToolCall("a", "get_conversations", args))
            assert rejected.payload == {"error": {"code": "invalid_cursor"}}
        assert ids == ["c0", "c1", "c2", "c3", "c4", "last"]


def test_sqlite_progress_handler_maps_interruption_and_connection_is_read_only(database):
    with connect(database) as connection:
        subject = SQLiteInvestigationReader(connection).get_listing("subject")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM listings")
        reader = SQLiteInvestigationReader(connection)
        connection.set_progress_handler(lambda: 1, 1)
        with pytest.raises(InvestigationReadError) as error:
            reader.cohort_metrics(subject, WINDOW, 48, "seller")
        assert error.value.interrupted


@pytest.mark.parametrize("flags", [
    ["--provider", "gemini"], ["--live"], ["--live", "--provider", "gemini"],
    ["--live", "--provider", "gemini", "--model", "unapproved"],
])
def test_cli_never_initializes_external_provider_without_explicit_full_opt_in(database, flags, monkeypatch):
    def unexpected(model):
        pytest.fail("Attempted to initialize a provider without explicit approval")

    monkeypatch.setattr("marketplace_agent.investigation_cli._make_live_provider", unexpected)
    assert main(["investigate", "--listing-id", "subject", "--db", str(database), *flags]) == 2


def test_default_cli_stays_fake_with_gemini_configured_and_keeps_database_intact(database, monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-must-not-appear")
    before = database.read_bytes()
    assert main(["investigate", "--listing-id", "subject", "--db", str(database), "--trace"]) == 0
    stdout = capsys.readouterr().out
    assert "test-key-must-not-appear" not in stdout
    result = loads(stdout)
    assert result["provider"] == "fake" and result["stop_reason"] == "completed"
    assert result["trace"][0]["stage"] == "scope" and database.read_bytes() == before


def test_cli_never_creates_a_missing_database_and_rejects_unknown_schema(tmp_path, capsys):
    path = tmp_path / "missing.sqlite3"
    args = ["investigate", "--listing-id", "subject", "--db", str(path)]
    assert main(args) == 1 and not path.exists()
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 99")
    assert main(args) == 1
    assert str(path) not in capsys.readouterr().err


@pytest.fixture
def gemini_investigate(database):
    pytest.importorskip("google.genai")
    httpx2 = pytest.importorskip("httpx2")
    from marketplace_agent.infrastructure.llm.gemini import GeminiProvider

    def run(*turns):
        sent = []
        steps = iter(turns)

        def exchange(request):
            sent.append(request)
            reply = next(steps)
            return reply(request) if callable(reply) else httpx2.Response(200, json=_gemini_response(reply))

        provider = GeminiProvider("fixture-model", "test-api-key", transport=httpx2.MockTransport(exchange))
        with connect(database) as connection:
            reader = SQLiteInvestigationReader(connection)
            result = InvestigationService(reader, lambda: provider, provider="gemini").investigate(
                InvestigationRequest("subject", window=WINDOW),
            )
        assert provider._client is None
        return result, sent

    return run


def _gemini_response(parts):
    return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": parts}}]}


def _gemini_call(name, id_, **fields):
    return {"functionCall": {"name": name, "id": id_, **fields}}


def _gemini_final(*ids):
    return [{"text": json_text({
        "summary": "Scoped SQLite evidence received." if ids else "Insufficient evidence.",
        "evidence_call_ids": list(ids), "uncertainties": [] if ids else ["insufficient_evidence"],
    })}]


def _wire_results(request):
    last = loads(request.content)["contents"][-1]
    assert last["role"] == "tool"
    return [part["functionResponse"] for part in last["parts"]]


def test_gemini_business_schemas_and_successful_results_reach_sqlite(gemini_investigate):
    parts = [
        _gemini_call("get_listing", "native-a", args={}),
        _gemini_call("get_listing_metrics", "native-b"),
        _gemini_call("get_market_comparison", "native-c", args=None),
        _gemini_call("get_seller_metrics", "native-d", args={}),
        _gemini_call("get_category_metrics", "native-e", args={}),
        _gemini_call("get_conversations", "native-f", args={"limit": 2}),
    ]
    result, sent = gemini_investigate(parts, _gemini_final("call-2", "call-6"))
    assert result.stop_reason is StopReason.COMPLETED and result.counters.tools_executed == 6
    assert result.counters.tools_rejected == 0 and len(sent) == 2

    declared = loads(sent[0].content)["tools"][0]["functionDeclarations"]
    registry = ToolRegistry()
    assert {item["name"]: item["parameters_json_schema"] for item in declared} == {
        definition.name: definition.parameters for definition in registry.definitions
    }
    for item in declared:
        schema = item["parameters_json_schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert not schema.get("required")
        if item["name"] == "get_conversations":
            assert schema["properties"] == {
                "cursor": {"type": "string", "minLength": 32, "maxLength": 32},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5},
            }
        else:
            assert schema["properties"] == {}

    responses = _wire_results(sent[1])
    assert [r["id"] for r in responses] == [f"native-{i}" for i in "abcdef"]
    assert all("result" in r["response"] for r in responses)
    assert responses[1]["response"]["result"]["observed_views"] == 60
    page = responses[-1]["response"]["result"]
    assert [c["id"] for c in page["conversations"]] == ["c0"]
    assert page["page_truncated"] is True


def test_gemini_reuses_cursor_from_successful_continuation(gemini_investigate):
    def next_page(request):
        import httpx2

        page = _wire_results(request)[0]["response"]["result"]
        assert [c["id"] for c in page["conversations"]] == ["c0"]
        assert page["page_truncated"] is True
        following = _gemini_call("get_conversations", "second", args={"cursor": page["next_cursor"], "limit": 2})
        return httpx2.Response(200, json=_gemini_response([following]))

    result, sent = gemini_investigate(
        [_gemini_call("get_conversations", "first", args={"limit": 2})],
        next_page,
        _gemini_final("call-1", "call-2"),
    )
    assert result.stop_reason is StopReason.COMPLETED and result.counters.tools_executed == 2
    assert result.evidence[1].excerpt["conversation_ids"] == ["c1"]
    assert len(sent) == 3


def test_gemini_mixed_continuation_rejects_extras_and_preserves_native_parts(gemini_investigate):
    blocked = _gemini_call("get_listing", "native-a", args={
        "listing_id": "other-listing", "secret-shaped-property": "private-input",
    })
    blocked["thoughtSignature"] = "AQID"
    parts = [{"text": "Requesting data."}, blocked, _gemini_call("get_listing_metrics", "native-b", args={}),
             _gemini_call("get_conversations", "native-c", args={"limit": True, "cursor": "x"})]
    result, sent = gemini_investigate(parts, _gemini_final("call-2"))
    assert result.stop_reason is StopReason.COMPLETED
    assert result.counters.tools_executed == 1 and result.counters.tools_rejected == 2
    assert loads(sent[1].content)["contents"][-2]["parts"] == parts
    first, successful, paged = _wire_results(sent[1])
    assert successful == {"id": "native-b", "name": "get_listing_metrics", "response": {"result": result.evidence[0].excerpt}}
    assert (first["id"], first["name"], paged["id"], paged["name"]) == (
        "native-a", "get_listing", "native-c", "get_conversations",
    )
    for failure in (first, paged):
        assert failure["response"]["error"]["error"] == {"code": "invalid_arguments"}
    first_feedback = first["response"]["error"]["validation_feedback"]
    page_feedback = paged["response"]["error"]["validation_feedback"]
    assert first_feedback == {"category": "unexpected_properties", "allowed_arguments": [], "example_arguments": {},
                              "correction": "Pass an empty JSON object: {}."}
    assert page_feedback["category"] == "incompatible_type" and page_feedback["allowed_arguments"] == ["limit", "cursor"]
    assert page_feedback["example_arguments"] == {} and "next_cursor" in page_feedback["pagination"]
    assert "private-input" not in json_text(first_feedback) and "secret-shaped-property" not in json_text(first_feedback)
    rejected = [event for event in result.trace if event.outcome == "rejected"]
    extra, paging = [event.argument_validation for event in rejected]
    assert [(e.call_id, e.tool) for e in rejected] == [("call-1", "get_listing"), ("call-3", "get_conversations")]
    assert extra.category == "unexpected_properties" and extra.unexpected_property_count == extra.property_count == 2
    assert paging.category == "incompatible_type" and paging.arguments_type == "object"
    assert [(m.field, m.expected_type, m.received_type) for m in paging.incompatible_types] == [
        ("limit", "integer", "boolean"),
    ]
    assert paging.limit_violations == ("cursor",) and paging.missing_required_fields == ()
    serialized = json_text(asdict(result))
    for sensitive in ("secret-shaped-property", "private-input", "other-listing", "AQID", "test-api-key"):
        assert sensitive not in serialized


@pytest.mark.parametrize("failure", [None, "read", "connect", "http-504"])
def test_gemini_continuation_with_only_errors_and_timeout_classification(gemini_investigate, failure):
    def second_turn(request):
        import httpx2

        assert request.extensions["timeout"] == {
            "connect": 20.0, "read": 20.0, "write": 20.0, "pool": 20.0,
        }
        assert request.headers["x-server-timeout"] == "20"
        responses = _wire_results(request)
        assert [r["id"] for r in responses] == ["a", "b", "c"]
        assert [r["response"]["error"]["error"]["code"] for r in responses] == [
            "invalid_arguments", "invalid_arguments", "invalid_cursor",
        ]
        if failure == "read":
            raise httpx2.ReadTimeout("private transport detail")
        if failure == "connect":
            raise httpx2.ConnectTimeout("private transport detail")
        if failure == "http-504":
            return httpx2.Response(504, json={"error": {"code": 504, "message": "private transport detail"}})
        return httpx2.Response(200, json=_gemini_response(_gemini_final()))

    result, sent = gemini_investigate([
        _gemini_call("get_market_comparison", "a", args={"listing_id": "partial"}),
        _gemini_call("get_conversations", "b", args={"limit": 2.0}),
        _gemini_call("get_conversations", "c", args={"cursor": "0" * 32}),
    ], second_turn)
    assert result.counters.tools_executed == 0 and result.counters.tools_rejected == 3 and len(sent) == 2
    diagnostics = [e.argument_validation for e in result.trace if e.outcome == "rejected"]
    assert diagnostics[1].incompatible_types[0].received_type == "number"
    assert diagnostics[2].category == "unrecognized_cursor"
    assert "private transport detail" not in json_text(asdict(result))
    if failure:
        assert result.stop_reason is StopReason.PROVIDER_ERROR and result.error_code == "timeout"
        assert result.retryable is True
        diagnostic, = [event.provider_diagnostic for event in result.trace if event.provider_diagnostic]
        assert diagnostic.stage == "continuation"
        assert diagnostic.category == {
            "read": "read_timeout", "connect": "connect_timeout", "http-504": "http_error",
        }[failure]
        assert diagnostic.http_status == (504 if failure == "http-504" else None)
    else:
        assert result.stop_reason is StopReason.COMPLETED and result.evidence_status == "insufficient"


@pytest.mark.parametrize(("arguments", "error_code", "category", "argument_type", "violations"), [
    (None, "invalid_arguments", "expected_object", "null", ()),
    ([], "invalid_arguments", "expected_object", "array", ()),
    ({"limit": 6}, "invalid_arguments", "limit_violation", "object", ("limit",)),
    ({"cursor": "guess"}, "invalid_cursor", "limit_violation", "object", ("cursor",)),
])
def test_tool_argument_diagnostics_distinguish_shape_and_limits(
    database, arguments, error_code, category, argument_type, violations,
):
    with connect(database) as connection:
        exec_ = executor(SQLiteInvestigationReader(connection))
        diagnostics = []
        rejected = exec_.prepare(ToolCall("a", "get_conversations", arguments), on_invalid=diagnostics.append)
    assert rejected.payload == {"error": {"code": error_code}}
    diagnostic, = diagnostics
    assert diagnostic.category == category and diagnostic.arguments_type == argument_type
    assert diagnostic.limit_violations == violations


def test_live_investigation_uses_explicit_cli_selection_and_loads_only_credentials(
    database, tmp_path, monkeypatch, capsys,
):
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("google.genai")
    from marketplace_agent.infrastructure.llm.gemini import GeminiProvider

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LLM_MODEL=gemini-2.5-flash-lite\nGEMINI_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "unrecognized-provider")
    monkeypatch.setenv("LLM_MODEL", "gemini-3-flash-preview")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "invalid-smoke-only-timeout")
    monkeypatch.setenv("GEMINI_API_KEY", "process-api-key")
    sent = []

    def exchange(request):
        sent.append(request)
        return httpx2.Response(503, json={"error": {"status": "UNAVAILABLE", "message": "process-api-key"}})

    monkeypatch.setattr(
        "marketplace_agent.infrastructure.llm.gemini.GeminiProvider",
        lambda model, key: GeminiProvider(model, key, transport=httpx2.MockTransport(exchange)),
    )
    assert main([
        "investigate", "--listing-id", "subject", "--db", str(database), "--live", "--provider", "gemini",
        "--model", "gemini-3.1-flash-lite", "--trace",
    ]) == 1
    captured = capsys.readouterr()
    assert not captured.err and "process-api-key" not in captured.out
    output = loads(captured.out)
    assert output["provider"] == "gemini" and output["model"] == "gemini-3.1-flash-lite"
    diagnostic, = [event["provider_diagnostic"] for event in output["trace"] if "provider_diagnostic" in event]
    assert diagnostic["stage"] == "initial_generation" and diagnostic["http_status"] == 503
    assert diagnostic["error_code"] == "unavailable"
    request, = sent
    assert request.method == "POST" and "gemini-3.1-flash-lite" in request.url.path
    assert request.headers["x-goog-api-key"] == "process-api-key"


def test_trace_on_cli_configuration_failure_redacts_invalid_model(database, capsys):
    assert main([
        "investigate", "--listing-id", "subject", "--db", str(database), "--provider", "gemini",
        "--model", "private-unapproved-model-input", "--trace",
    ]) == 2
    captured = capsys.readouterr()
    report = loads(captured.err.splitlines()[-1])
    assert report["model"] is None and "private-unapproved-model-input" not in captured.err
    assert report["trace"][0]["provider_diagnostic"]["stage"] == "configuration"
