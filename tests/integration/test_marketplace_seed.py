from dataclasses import replace
from datetime import timedelta
from json import loads
from pathlib import Path
import sqlite3

import pytest

from marketplace_agent.application.interfaces.marketplace import DatasetConflict
from marketplace_agent.application.marketplace_queries import default_window, read_listing_snapshot
from marketplace_agent.application.seed_marketplace import SeedBundle, seed_marketplace
from marketplace_agent.infrastructure.persistence.marketplace import SQLiteMarketplace
from marketplace_agent.infrastructure.persistence.sqlite import connect, migrate
from marketplace_agent.infrastructure.synthetic.ground_truth import read_ground_truth, write_ground_truth
from marketplace_agent.infrastructure.synthetic.marketplace import (
    DEFAULT_REFERENCE_DATE, DEFAULT_SEED, SCENARIO_COUNTS, generate_marketplace,
)
from marketplace_agent.infrastructure.synthetic.quality import audit_dataset
from marketplace_agent.main import main


@pytest.fixture(scope="module")
def bundle() -> SeedBundle:
    return generate_marketplace(DEFAULT_SEED, DEFAULT_REFERENCE_DATE)


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory, bundle: SeedBundle) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("marketplace-dataset")
    database, labels = root / "runtime.sqlite3", root / "evaluation" / "ground-truth.json"
    with connect(database, writable=True) as connection:
        migrate(connection)
        repository = SQLiteMarketplace(connection)
        receipt = seed_marketplace(bundle, repository, repository, lambda payload: write_ground_truth(labels, payload))
        assert receipt.created
    return database, labels


def test_same_seed_has_same_data_fingerprint_and_safe_rerun(
    bundle: SeedBundle, published: tuple[Path, Path], tmp_path: Path,
) -> None:
    repeated = generate_marketplace(DEFAULT_SEED, DEFAULT_REFERENCE_DATE)
    assert bundle == repeated
    with connect(tmp_path / "repeated.sqlite3", writable=True) as connection:
        migrate(connection)
        repository = SQLiteMarketplace(connection)
        first = repository.seed(repeated.dataset)
        assert first.created and first.fingerprint == read_ground_truth(published[1])["fingerprint"]
        again = repository.seed(repeated.dataset)
        assert not again.created and again.fingerprint == first.fingerprint
        assert connection.execute("SELECT count(*) FROM listings").fetchone()[0] == 1000
        assert connection.execute("SELECT count(*) FROM messages").fetchone()[0] == len(bundle.dataset.messages)
        different = replace(repeated.dataset, identity=replace(repeated.dataset.identity, seed=123))
        with pytest.raises(DatasetConflict, match="different dataset"):
            repository.seed(different)
        connection.execute("UPDATE listings SET photo_count = photo_count + 1 WHERE id = ?",
                           (bundle.dataset.listings[0].id,))
        with pytest.raises(DatasetConflict, match="differ from the dataset fingerprint"):
            repository.seed(repeated.dataset)


@pytest.mark.parametrize(("defect", "error", "message"), [
    ("foreign_key", sqlite3.IntegrityError, "FOREIGN KEY"),
    ("temporal", DatasetConflict, "messages_outside_conversation_history"),
    ("sale", DatasetConflict, "days_with_sales_without_same_day_responses"),
])
def test_seed_rolls_back_if_an_insert_or_temporal_check_fails(
    bundle: SeedBundle, tmp_path: Path, defect: str, error: type[Exception], message: str,
) -> None:
    if defect == "sale":
        days = bundle.dataset.metric_days
        idx = next(index for index, day in enumerate(days) if day.views == 0)
        broken = replace(bundle.dataset, metric_days=(*days[:idx], replace(days[idx], observed_sales=1), *days[idx + 1:]))
    else:
        original = bundle.dataset.messages[-1]
        changed = (replace(original, conversation_id="unknown") if defect == "foreign_key" else
                   replace(original, sent_at=default_window(DEFAULT_REFERENCE_DATE).as_of))
        broken = replace(bundle.dataset, messages=(*bundle.dataset.messages[:-1], changed))
    with connect(tmp_path / "rollback.sqlite3", writable=True) as connection:
        migrate(connection)
        repository = SQLiteMarketplace(connection)
        with pytest.raises(error, match=message):
            repository.seed(broken)
        for table in ("categories", "product_families", "sellers", "listings", "listing_metric_days",
                      "conversations", "messages", "seed_metadata"):
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_export_failure_is_recoverable_and_runtime_does_not_need_labels(
    bundle: SeedBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, labels = tmp_path / "runtime.sqlite3", tmp_path / "evaluation" / "ground-truth.json"

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("Simulated atomic export failure")

    with connect(database, writable=True) as connection:
        migrate(connection)
        repository = SQLiteMarketplace(connection)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", fail_replace)
            with pytest.raises(OSError, match="Simulated atomic export failure"):
                seed_marketplace(bundle, repository, repository, lambda payload: write_ground_truth(labels, payload))
        assert not labels.exists() and not list(labels.parent.glob("*.tmp"))
        saved_fingerprint = repository.dataset_receipt().fingerprint

    with connect(database) as connection:
        reader = SQLiteMarketplace(connection)
        snapshot = read_listing_snapshot(reader, bundle.dataset.listings[0].id, default_window(DEFAULT_REFERENCE_DATE))
        assert snapshot.listing.id == bundle.dataset.listings[0].id
        assert not any("evaluation" in row[0] or "scenario" in row[0]
                       for row in connection.execute("SELECT name FROM sqlite_schema"))

    with connect(database, writable=True) as connection:
        repository = SQLiteMarketplace(connection)
        recovered = seed_marketplace(bundle, repository, repository, lambda payload: write_ground_truth(labels, payload))
        assert not recovered.created and recovered.fingerprint == saved_fingerprint
        assert read_ground_truth(labels)["fingerprint"] == saved_fingerprint


def test_persisted_dataset_meets_approved_distributions_and_integrity(published: tuple[Path, Path]) -> None:
    database, labels = published
    ground_truth = read_ground_truth(labels)
    with connect(database) as connection:
        report = audit_dataset(connection, ground_truth)
        assert report["primary_scenarios"] == SCENARIO_COUNTS
        assert report["seller_size_histogram"] == {1: 125, 3: 75, 10: 40, 25: 10}
        assert report["listings_with_insufficient_comparables"] == 20
        assert report["comparable_group_count"] == 52
        assert connection.execute("SELECT count(DISTINCT day_utc) FROM listing_metric_days").fetchone()[0] == 56
        assert report["integrity"]["sqlite"] == "ok"
        assert report["integrity"]["foreign_key_violations"] == 0
        assert not any(report["integrity"]["temporal_violations"].values())
        assert report["missing_and_zero"]["missing_view_days"] > 0
        assert report["missing_and_zero"]["days_with_zero_views"] > 0
        count, views, buyers = connection.execute("""
            WITH covered AS (
                SELECT l.id, sum(d.views) AS views FROM listings l
                JOIN listing_metric_days d ON d.listing_id = l.id GROUP BY l.id
                HAVING count(*) = julianday(?) - julianday(date(l.published_at, 'unixepoch'))
                    AND sum(d.views) > 0
            ) SELECT count(*), sum(views), sum((
                SELECT count(DISTINCT buyer_key) FROM conversations c WHERE c.listing_id = covered.id
            )) FROM covered""", (DEFAULT_REFERENCE_DATE.isoformat(),)).fetchone()
        contacts = report["contacts"]
        assert contacts["listings_with_defined_contact_rate"] == count
        assert contacts["views_in_defined_rates"] == views and contacts["buyers_in_defined_rates"] == buyers
        assert contacts["pooled_contact_rate"] == pytest.approx(buyers / views)
        assert sum(contacts["undefined_contact_rate_reasons"].values()) == report["counts"]["listings"] - count
        with pytest.raises(DatasetConflict, match="do not match"):
            audit_dataset(connection, {**ground_truth, "fingerprint": "0" * 64})


def test_time_and_seller_effects_are_observable_in_the_generated_cohorts(published: tuple[Path, Path]) -> None:
    database, labels = published
    entries = loads(labels.read_text(encoding="utf-8"))["labels"]
    affected = [row["listing_id"] for row in entries if row["primary_scenario"] == "category_downturn"]
    placeholders = ",".join("?" for _ in affected)
    boundary = (DEFAULT_REFERENCE_DATE - timedelta(days=21)).isoformat()
    with connect(database) as connection:
        cohorts = connection.execute(f"""SELECT l.category_id, l.region, count(DISTINCT l.id),
            avg(CASE WHEN d.day_utc < ? THEN d.views END),
            avg(CASE WHEN d.day_utc >= ? THEN d.views END)
            FROM listings l JOIN listing_metric_days d ON d.listing_id = l.id
            WHERE l.id IN ({placeholders}) GROUP BY l.category_id, l.region""",
            (boundary, boundary, *affected),
        ).fetchall()
        assert len(cohorts) == 2
        assert all(size == 30 and recent < earlier * 0.75 for _, _, size, earlier, recent in cohorts)

    def on_time_rate(scenario: str) -> float:
        replies = [row["observable_evidence"]["metrics"]["replies"] for row in entries
                   if row["primary_scenario"] == scenario]
        return sum(row["on_time"] for row in replies) / sum(row["eligible"] for row in replies)

    assert on_time_rate("healthy") > 0.65
    assert on_time_rate("unanswered") < 0.35


def test_marketplace_cli_seeds_reuses_and_reads_without_labels(
    published: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    database, labels = published
    exported_db, exported_labels = tmp_path / "cli.sqlite3", tmp_path / "cli-labels.json"
    seed_args = ["seed", "--db", str(exported_db), "--ground-truth", str(exported_labels)]
    assert main(seed_args) == 0
    created = loads(capsys.readouterr().out)
    assert created["status"] == "created" and created["listings"] == 1000
    assert main(seed_args) == 0
    reused = loads(capsys.readouterr().out)
    assert reused["status"] == "reused" and reused["fingerprint"] == created["fingerprint"]
    exported_labels.unlink()

    assert main(["listings", "--db", str(exported_db), "--limit", "1"]) == 0
    listing_id = loads(capsys.readouterr().out)[0]["id"]
    assert main(["listing", "--db", str(exported_db), "--listing-id", listing_id]) == 0
    assert loads(capsys.readouterr().out)["id"] == listing_id
    assert main(["metrics", "--db", str(exported_db), "--listing-id", listing_id, "--response-hours", "24"]) == 0
    metrics = loads(capsys.readouterr().out)
    assert metrics["response_sla_hours"] == 24 and "price_benchmark" in metrics
    assert not exported_labels.exists()

    output = tmp_path / "quality.json"
    assert main(["dataset-quality", "--db", str(database), "--ground-truth", str(labels), "--output", str(output)]) == 0
    assert loads(output.read_text(encoding="utf-8"))["fingerprint"] == created["fingerprint"]


def test_historical_cli_uses_window_end_unless_cutoff_is_explicit(
    published: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    database, _ = published
    args = ["metrics", "--db", str(database), "--listing-id", "28a8265559695e909bd8e45062a3366a",
            "--start", "2026-10-06", "--end", "2026-10-13"]
    assert main(args) == 0
    historical = loads(capsys.readouterr().out)
    assert main([*args, "--as-of", "2026-10-13"]) == 0
    assert loads(capsys.readouterr().out) == historical
    assert historical["window"]["as_of"] == historical["price_benchmark"]["as_of"] == "2026-10-13T00:00:00+00:00"
    assert historical["price_benchmark"]["sample_size"] == 10
    assert historical["price_benchmark"]["criteria"]["excluded_listing_id"] == args[4]
    assert main([*args, "--as-of", "2026-12-01"]) == 0
    later = loads(capsys.readouterr().out)
    assert later["price_benchmark"]["sample_size"] == 29
    assert later["metrics"]["observed_views"] == historical["metrics"]["observed_views"]
    assert later["metrics"]["replies"]["eligible"] > historical["metrics"]["replies"]["eligible"]


def test_cli_distinguishes_intraday_incomplete_and_prepublication_windows(
    published: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    database, _ = published
    args = ["metrics", "--db", str(database), "--listing-id", "12821af187295d35b0710cee980cb3bf"]
    assert main(args) == 0
    default = loads(capsys.readouterr().out)
    assert default["window"]["start"] == "2026-11-03"
    assert default["metrics"]["contact_rate_undefined_reason"] == "no_coverage"
    assert default["metrics"]["replies"]["unanswered_rate"] == 0.0
    assert default["metrics"]["replies"]["sla_breach_rate"] == 0.25
    assert "unanswered_rate" not in default and "pending" not in default["metrics"]["replies"]

    assert main([*args, "--as-of", "2026-11-30T12:00:00Z"]) == 0
    intraday = loads(capsys.readouterr().out)
    assert intraday["window"]["end"] == "2026-11-30"
    assert main([*args, "--start", "2026-11-24", "--end", "2026-12-01", "--as-of", "2026-11-30T12:00:00Z"]) == 1
    assert "ending at or before the cutoff" in capsys.readouterr().err

    assert main([*args, "--start", "2026-10-06", "--end", "2026-10-13"]) == 1
    assert "unavailable at the requested cutoff" in capsys.readouterr().err
    assert main([*args, "--start", "2026-10-06", "--end", "2026-10-13", "--as-of", "2026-12-01"]) == 0
    prepublication = loads(capsys.readouterr().out)["metrics"]
    assert prepublication["expected_days"] == 0 and prepublication["contact_rate_undefined_reason"] == "no_expected_days"
    assert all(prepublication["replies"][rate] is None for rate in (
        "on_time_reply_rate", "late_reply_rate", "unanswered_rate", "sla_breach_rate",
    ))
