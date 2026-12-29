"""Tests for SQLite snapshot storage, FastAPI endpoints, and CLI commands."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.cli import main as cli_main
from src.providers.mock_provider import MockRaceProvider
from src.storage import SnapshotStore

SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_race.csv"


def test_sqlite_snapshot_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test_snapshots.db"
    store = SnapshotStore(db_path)
    race = MockRaceProvider().fetch_race("ST_20261229_R03")

    inserted_60 = store.record_race_snapshot(race, minutes_to_post=60, captured_at="2026-12-29T05:00:00+00:00")
    inserted_30 = store.record_race_snapshot(race, minutes_to_post=30, captured_at="2026-12-29T05:30:00+00:00")

    assert inserted_60 == len(race.runners)
    assert inserted_30 == len(race.runners)
    assert store.count_snapshots() == len(race.runners) * 2
    assert store.list_race_ids() == ["ST_20261229_R03"]

    snaps = store.get_race_snapshots("ST_20261229_R03")
    assert len(snaps) == len(race.runners) * 2
    assert snaps[0].minutes_to_post == 60
    assert snaps[-1].minutes_to_post == 30

    opening_map = store.get_opening_odds_map("ST_20261229_R03")
    assert opening_map[1] == 3.4
    assert 13 not in opening_map  # non-starter excluded from opening odds map


def test_fastapi_endpoints_and_cors(tmp_path: Path) -> None:
    db_path = tmp_path / "api_snapshots.db"
    store = SnapshotStore(db_path)
    race = MockRaceProvider().fetch_race("ST_20261229_R03")
    store.record_race_snapshot(race, minutes_to_post=30)

    app = create_app(db_path=db_path)
    client = TestClient(app)

    # 1. GET /health
    res_health = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert res_health.status_code == 200
    assert res_health.headers.get("access-control-allow-origin") == "*"
    health_data = res_health.json()
    assert health_data["status"] == "ok"
    assert health_data["snapshot_count"] == len(race.runners)

    # 2. GET /analyze
    res_analyze = client.get("/analyze?provider=mock&strategy=ev&bankroll=10000&kelly=0.25")
    assert res_analyze.status_code == 200
    pred = res_analyze.json()
    assert pred["race_id"] == "ST_20261229_R03"
    assert pred["best_pick"] is not None
    assert abs(sum(r["fair_market_prob"] for r in pred["runners"]) - 1.0) < 1e-6
    assert abs(sum(r["model_prob"] for r in pred["runners"]) - 1.0) < 1e-6

    # 3. POST /analyze/csv
    csv_bytes = SAMPLE_CSV_PATH.read_bytes()
    res_upload = client.post(
        "/analyze/csv?strategy=kelly&bankroll=10000&kelly=0.25",
        files={"file": ("sample_race.csv", csv_bytes, "text/csv")},
    )
    assert res_upload.status_code == 200
    upload_pred = res_upload.json()
    assert upload_pred["race_id"] == "ST_20261229_R03"
    assert upload_pred["strategy"] == "kelly"
    assert upload_pred["active_runner_count"] == 12

    # 4. GET /races/{race_id}/snapshots
    res_snaps = client.get("/races/ST_20261229_R03/snapshots")
    assert res_snaps.status_code == 200
    snaps_data = res_snaps.json()
    assert snaps_data["count"] == len(race.runners)
    assert len(snaps_data["by_horse"]) == len(race.runners)


def test_cli_analyze_and_snapshot_offline(tmp_path: Path, capsys) -> None:
    out_json = tmp_path / "out.json"
    out_csv = tmp_path / "out.csv"
    db_file = tmp_path / "cli.db"

    rc1 = cli_main(
        [
            "analyze",
            "--provider",
            "csv",
            "--input",
            str(SAMPLE_CSV_PATH),
            "--export-json",
            str(out_json),
            "--export-csv",
            str(out_csv),
            "--print-gemini-prompt",
        ]
    )
    assert rc1 == 0
    assert out_json.exists()
    assert out_csv.exists()
    captured = capsys.readouterr().out
    assert "ST_20261229_R03" in captured
    assert "GEMINI 複核摘要 Prompt" in captured

    rc2 = cli_main(
        [
            "snapshot",
            "--provider",
            "csv",
            "--input",
            str(SAMPLE_CSV_PATH),
            "--minutes-to-post",
            "30",
            "--db",
            str(db_file),
        ]
    )
    assert rc2 == 0
    assert SnapshotStore(db_file).count_snapshots() == 13
