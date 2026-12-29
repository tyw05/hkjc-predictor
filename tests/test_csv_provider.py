"""Unit tests for CsvRaceProvider and reporting exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.engine import analyze_race
from src.providers.csv_provider import CsvRaceProvider
from src.reporter import build_gemini_prompt, export_csv, export_json, format_cli_table

SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_race.csv"


def test_load_sample_race_csv() -> None:
    provider = CsvRaceProvider(SAMPLE_CSV_PATH)
    race = provider.fetch_race()

    assert race.race_id == "ST_20261229_R03"
    assert race.venue == "ST"
    assert race.distance_m == 1400
    assert len(race.runners) == 13
    scratched = [r for r in race.runners if r.non_starter]
    assert len(scratched) == 1
    assert scratched[0].horse_no == 13


def test_csv_without_optional_columns(tmp_path: Path) -> None:
    csv_file = tmp_path / "minimal.csv"
    csv_file.write_text(
        "\n".join(
            [
                "race_id,race_date,venue,distance_m,horse_no,horse_name,jockey_trainer,win_odds,form_score,jt_score,draw,weight_lbs",
                "HV_20261229_R01,2026-12-29,HV,1000,1,馬一,潘頓/蔡約翰,2.8,85,88,2,126",
                "HV_20261229_R01,2026-12-29,HV,1000,2,馬二,布文/呂健威,4.2,80,82,5,124",
            ]
        ),
        encoding="utf-8",
    )

    provider = CsvRaceProvider(csv_file)
    race = provider.fetch_race()
    assert len(race.runners) == 2
    assert race.runners[0].open_odds is None
    assert race.runners[0].non_starter is False


def test_csv_missing_required_column_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("race_id,horse_no,horse_name\nR1,1,Test\n", encoding="utf-8")

    provider = CsvRaceProvider(bad_csv)
    with pytest.raises(ValueError, match="Missing required CSV columns"):
        provider.fetch_races()


def test_json_provider_and_exports(tmp_path: Path) -> None:
    json_file = tmp_path / "race.json"
    json_file.write_text(
        json.dumps(
            {
                "race_id": "ST_JSON_R01",
                "race_date": "2026-12-29",
                "venue": "ST",
                "distance_m": 1200,
                "runners": [
                    {
                        "horse_no": 1,
                        "horse_name": "飛駒一號",
                        "jockey_trainer": "潘頓/蔡約翰",
                        "win_odds": 3.0,
                        "open_odds": 4.0,
                        "form_score": 85,
                        "jt_score": 88,
                        "draw": 2,
                        "weight_lbs": 126,
                    },
                    {
                        "horse_no": 2,
                        "horse_name": "飛駒二號",
                        "jockey_trainer": "布文/羅富全",
                        "win_odds": 5.5,
                        "open_odds": 4.2,
                        "form_score": 78,
                        "jt_score": 80,
                        "draw": 9,
                        "weight_lbs": 124,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    race = CsvRaceProvider(json_file).fetch_race("ST_JSON_R01")
    pred = analyze_race(race)

    table = format_cli_table(pred)
    assert "ST_JSON_R01" in table
    assert "飛駒一號" in table

    out_json = export_json(pred, tmp_path / "out" / "result.json")
    out_csv = export_csv(pred, tmp_path / "out" / "result.csv")
    assert out_json.exists()
    assert out_csv.exists()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["race_id"] == "ST_JSON_R01"
    assert loaded["best_pick"] is not None
    assert len(loaded["runners"]) == 2

    prompt = build_gemini_prompt(pred)
    assert "ST_JSON_R01" in prompt
    assert "飛駒一號" in prompt
    assert "Steamer" in prompt
