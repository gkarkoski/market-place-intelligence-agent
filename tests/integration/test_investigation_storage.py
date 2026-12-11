"""Offline end-to-end history checks with isolated marketplace and history files."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime
from json import dumps, loads

import pytest

from marketplace_agent.application.agent.contracts import InvestigationRequest, StopReason
from marketplace_agent.application.agent.service import InvestigationService
from marketplace_agent.application.interfaces.investigation_store import (
    InvestigationConflict, InvestigationRecord, InvestigationStorageError,
)
from marketplace_agent.application.interfaces.llm import FinishReason, LlmResponse, ProviderErrorCode, ToolCall
from marketplace_agent.infrastructure.llm.fake import FakeProvider
from marketplace_agent.infrastructure.persistence.investigation_reads import SQLiteInvestigationReader
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore
from marketplace_agent.infrastructure.persistence.sqlite import connect, migrate
from marketplace_agent.main import main

FINGERPRINT = "a" * 64


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "market.sqlite3"
    posted = int(datetime(2026, 11, 30, tzinfo=UTC).timestamp())
    with connect(path, writable=True) as db:
        migrate(db)
        db.execute("INSERT INTO categories VALUES ('home', 'Casa')")
        db.execute("INSERT INTO product_families VALUES ('chair', 'home', 'Cadeira')")
        db.execute("INSERT INTO sellers VALUES ('seller', 0)")
        db.executemany(
            """INSERT INTO listings VALUES (?, 'seller', 'home', 'chair', 'SP', 'used',
               'Private fixture title', NULL, 800, 1, ?)""", [(key, posted) for key in ("a", "b")],
        )
        db.execute("INSERT INTO listing_metric_days VALUES ('a', '2026-11-30', 123, NULL)")
        db.execute("INSERT INTO seed_metadata VALUES (1, 42, 1, '2026-12-01', 1000, ?)", (FINGERPRINT,))
    return path


def investigate(dataset, store=None, listing="a", failure=None):
    calls = LlmResponse(FinishReason.TOOL_CALLS, tool_calls=(
        ToolCall("metrics", "get_listing_metrics", {}), ToolCall("price", "get_market_comparison", {}),
        ToolCall("repeat", "get_listing_metrics", {}), ToolCall("listing", "get_listing", {}),
    ))
    proposal = {"statement": "Check exposure.", "evidence_call_ids": ["metrics"],
                "fact_checks": [{"field": "listing.views.observed", "expected": 123}]}
    synthesis = LlmResponse(FinishReason.STOP, text=dumps({
        "summary": "Review the evidence.", "evidence_call_ids": ["metrics", "price"],
        "uncertainties": [] if listing == "a" else ["insufficient_evidence"],
        "hypotheses": [proposal],
        "recommendations": [{**proposal, "fact_checks": [{"field": "", "expected": "rejected-private-value"}]}],
    }))
    scripts = iter(((calls,), (failure or synthesis,)))
    request = InvestigationRequest(listing, response_hours=24, minimum_sample=1, objective="Private fixture objective")
    with connect(dataset) as db:
        service = InvestigationService(SQLiteInvestigationReader(db), lambda: FakeProvider(next(scripts)),
                                       provider="fake", collection_rounds=1, store=store)
        return service.investigate(request)


def test_restart_recovers_validated_snapshot_with_original_order_and_aliases(dataset, tmp_path):
    path = tmp_path / "history.sqlite3"
    result = investigate(dataset, SQLiteInvestigationStore(path))
    assert result.stop_reason is StopReason.COMPLETED
    saved = SQLiteInvestigationStore(path).get(FINGERPRINT, "a", result.run_id)
    assert datetime.fromisoformat(saved["recorded_at"]).tzinfo == UTC
    assert saved["dataset_fingerprint"] == FINGERPRINT
    assert (saved["response_hours"], saved["minimum_sample"]) == (24, 1)
    expected = loads(dumps(asdict(result)))
    del expected["trace"]
    assert {key: saved[key] for key in expected} == expected
    assert saved["evidence"][2]["original_call_id"] == "metrics"
    assert saved["evidence"][2]["excerpt"] is None
    assert saved["decision_validation"]["hypotheses"][0]["basis_status"] == "supported"
    assert saved["decision_validation"]["recommendations"][0]["basis_status"] == "not_supported"
    assert saved["decision_validation"]["model_text_status"] == "inconclusive"
    assert "trace" not in saved
    assert "Private fixture" not in dumps(saved) and "rejected-private-value" not in dumps(saved)


def test_history_is_scoped_to_dataset_and_listing_including_insufficient_runs(dataset, tmp_path):
    store = SQLiteInvestigationStore(tmp_path / "history.sqlite3")
    assert store.list_run_ids(FINGERPRINT, "a") == ()
    first = investigate(dataset, store)
    other = investigate(dataset, store, "b")
    last = investigate(dataset, store)
    assert store.list_run_ids(FINGERPRINT, "a") == (last.run_id, first.run_id)
    assert store.list_run_ids(FINGERPRINT, "b") == (other.run_id,)
    assert store.list_run_ids("b" * 64, "a") == ()
    assert store.get("b" * 64, "a", first.run_id) is None
    assert store.get(FINGERPRINT, "b", first.run_id) is None
    saved = store.get(FINGERPRINT, "b", other.run_id)
    assert saved["stop_reason"] == "insufficient_evidence"
    assert saved["facts"]["evidence"][0]["payload"]["views"]["observed"] is None
    assert saved["decision_validation"]["hypotheses"][0]["basis_status"] == "inconclusive"


def test_replay_is_atomic_across_independent_writers_and_conflicts_never_overwrite(dataset, tmp_path):
    path = tmp_path / "history.sqlite3"
    record = InvestigationRecord(FINGERPRINT, 24, 1, investigate(dataset))
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = list(pool.map(lambda _: SQLiteInvestigationStore(path).save(record), range(2)))
    assert sorted(writes) == [False, True]
    store = SQLiteInvestigationStore(path)
    previous = store.get(FINGERPRINT, "a", record.result.run_id)
    assert store.save(record) is False
    for conflict in (replace(record, response_hours=12), replace(record, dataset_fingerprint="b" * 64),
                     replace(record, result=replace(record.result, listing_id="b")),
                     replace(record, result=replace(record.result, elapsed_ms=999999.0))):
        with pytest.raises(InvestigationConflict):
            store.save(conflict)
    assert store.get(FINGERPRINT, "a", record.result.run_id) == previous
    assert store.list_run_ids(FINGERPRINT, "b") == ()
    with connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM executions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM investigation_evidence").fetchone()[0] == 4
        assert db.execute("SELECT COUNT(*) FROM investigations").fetchone()[0] == 1
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_final_insert_failure_rolls_back_all_new_rows_and_allows_retry(dataset, tmp_path):
    path = tmp_path / "history.sqlite3"
    store = SQLiteInvestigationStore(path)
    first = investigate(dataset, store)
    record = InvestigationRecord(FINGERPRINT, 24, 1, investigate(dataset))
    with connect(path, writable=True) as db:
        db.execute("""CREATE TRIGGER fail_last BEFORE INSERT ON investigations
                      BEGIN SELECT RAISE(ABORT, 'fixture interruption'); END""")
    with pytest.raises(InvestigationStorageError):
        store.save(record)
    with connect(path, writable=True) as db:
        for table in ("executions", "investigation_evidence", "investigations"):
            assert db.execute(f"SELECT DISTINCT run_id FROM {table}").fetchall()[0][0] == first.run_id
            assert db.execute(f"SELECT 1 FROM {table} WHERE run_id = ?", (record.result.run_id,)).fetchone() is None
        db.execute("DROP TRIGGER fail_last")
    assert SQLiteInvestigationStore(path).save(record) is True
    assert store.list_run_ids(FINGERPRINT, "a") == (record.result.run_id, first.run_id)


@pytest.mark.parametrize("failure, reason", [
    (ProviderErrorCode.TIMEOUT, "provider_error"),
    (LlmResponse(FinishReason.STOP, text="private malformed output"), "invalid_final"),
])
def test_failed_synthesis_preserves_evidence_without_fabricating_analysis(dataset, tmp_path, failure, reason):
    store = SQLiteInvestigationStore(tmp_path / "history.sqlite3")
    result = investigate(dataset, store, failure=failure)
    saved = store.get(FINGERPRINT, "a", result.run_id)
    assert saved["stop_reason"] == reason
    assert saved["analysis"] is saved["interpretation"] is saved["decision_validation"] is None
    assert saved["facts"]["evidence"] and len(saved["evidence"]) == 4
    assert "private malformed output" not in dumps(saved)
    if reason == "provider_error":
        assert saved["retryable"] is True and saved["error_code"] == "timeout"


def test_cli_persists_only_authorized_runs_and_keeps_marketplace_unchanged(dataset, capsys):
    before = dataset.read_bytes()
    path = dataset.with_name(dataset.name + ".investigations.sqlite3")
    args = ["investigate", "--db", str(dataset), "--listing-id"]
    assert main([*args, "missing"]) == 2
    capsys.readouterr()
    assert not path.exists()
    assert main([*args, "a"]) == 0
    result = loads(capsys.readouterr().out)
    assert SQLiteInvestigationStore(path).list_run_ids(FINGERPRINT, "a") == (result["run_id"],)
    assert dataset.read_bytes() == before


def test_cli_rejects_foreign_history_without_mutation_or_false_success(dataset, capsys):
    path = dataset.with_name(dataset.name + ".investigations.sqlite3")
    path.write_bytes(dataset.read_bytes())
    before = path.read_bytes()
    assert main(["investigate", "--db", str(dataset), "--listing-id", "a"]) == 1
    output = capsys.readouterr()
    assert not output.out and "history_unavailable" in output.err and str(path) not in output.err
    assert path.read_bytes() == before
