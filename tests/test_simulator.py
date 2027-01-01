"""Unit tests for Monte Carlo and CSV backtest simulator, CLI, and FastAPI endpoint."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.cli import main as cli_main
from src.simulator import (
    format_simulation_report,
    run_csv_backtest_simulation,
    run_monte_carlo_simulation,
)


def test_monte_carlo_reproducible_and_valid_ranges() -> None:
    res1 = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=80,
        stake_hkd=10.0,
        strategy="win",
        bet_type="win",
        only_bet_signal=False,
        seed=42,
    )
    res2 = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=80,
        stake_hkd=10.0,
        strategy="win",
        bet_type="win",
        only_bet_signal=False,
        seed=42,
    )
    assert res1 == res2
    assert res1.mode == "monte_carlo"
    assert res1.races_evaluated == 80
    assert res1.races_selected == 80
    assert 0.0 <= res1.hit_rate_pct <= 100.0
    assert 0.0 <= res1.prob_profit_pct <= 100.0
    assert res1.p10_pnl_hkd <= res1.median_pnl_hkd <= res1.p90_pnl_hkd


def test_monte_carlo_place_has_higher_hit_rate_than_win() -> None:
    win_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=120,
        stake_hkd=10.0,
        strategy="win",
        bet_type="win",
        seed=2027,
    )
    place_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=120,
        stake_hkd=10.0,
        strategy="win",
        bet_type="place",
        seed=2027,
    )
    assert place_res.hit_rate_pct > win_res.hit_rate_pct
    assert place_res.avg_bet_odds < win_res.avg_bet_odds


def test_monte_carlo_only_bet_filters_races_and_edge_improves_roi() -> None:
    all_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=150,
        bet_type="win",
        only_bet_signal=False,
        signal_edge=0.0,
        seed=99,
    )
    bet_only_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=150,
        bet_type="win",
        only_bet_signal=True,
        signal_edge=0.0,
        seed=99,
    )
    assert bet_only_res.races_selected < all_res.races_selected
    assert bet_only_res.selectivity_pct < 100.0

    edge_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=250,
        bet_type="win",
        only_bet_signal=False,
        signal_edge=0.8,
        seed=99,
    )
    no_edge_res = run_monte_carlo_simulation(
        trials=200,
        bets_per_trial=20,
        pool_races=250,
        bet_type="win",
        only_bet_signal=False,
        signal_edge=0.0,
        seed=99,
    )
    assert edge_res.flat_roi_pct > no_edge_res.flat_roi_pct


def test_csv_backtest_simulation_win_and_place(tmp_path: Path) -> None:
    csv_file = tmp_path / "hist.csv"
    csv_file.write_text(
        "\n".join(
            [
                "race_id,race_date,venue,distance_m,horse_no,horse_name,jockey_trainer,win_odds,place_odds,form_score,jt_score,draw,weight_lbs,result",
                "ST_20270101_R01,2027-01-01,ST,1400,1,FavWin,Purton/Size,2.1,1.3,88,90,2,128,1",
                "ST_20270101_R01,2027-01-01,ST,1400,2,Second,Teetan/Cruz,4.5,1.8,76,75,5,124,2",
                "ST_20270101_R01,2027-01-01,ST,1400,3,Third,Ho/Lui,8.0,2.5,68,70,8,120,3",
                "ST_20270101_R01,2027-01-01,ST,1400,4,Longshot,Wong/Fownes,18.0,4.5,55,58,10,118,4",
                "ST_20270101_R02,2027-01-01,ST,1200,1,FavPlace,Purton/Size,2.3,1.4,86,88,3,127,2",
                "ST_20270101_R02,2027-01-01,ST,1200,2,WinnerTwo,Bowman/Hayes,4.2,1.7,78,79,4,125,1",
                "ST_20270101_R02,2027-01-01,ST,1200,3,MidRunner,Badal/Ng,9.5,2.8,66,68,7,121,3",
                "ST_20270101_R02,2027-01-01,ST,1200,4,TailRunner,Chung/Yip,22.0,5.0,52,55,11,117,4",
            ]
        ),
        encoding="utf-8",
    )

    win_res = run_csv_backtest_simulation(
        csv_path=csv_file,
        trials=100,
        bets_per_trial=10,
        stake_hkd=10.0,
        strategy="win",
        bet_type="win",
        seed=7,
    )
    assert win_res.mode == "csv_backtest"
    assert win_res.races_evaluated == 2
    assert win_res.races_selected == 2
    assert win_res.hit_rate_pct == 50.0  # 1/2 won

    place_res = run_csv_backtest_simulation(
        csv_path=csv_file,
        trials=100,
        bets_per_trial=10,
        stake_hkd=10.0,
        strategy="win",
        bet_type="place",
        seed=7,
    )
    assert place_res.hit_rate_pct == 100.0  # both finished in top 2 (field_size=4 -> place_cutoff=2)
    report = format_simulation_report(place_res)
    assert "HKJC 模擬回測報告" in report
    assert "100.00%" in report


def test_cli_simulate_and_export_json(tmp_path: Path) -> None:
    out_json = tmp_path / "sim_out.json"
    code = cli_main(
        [
            "simulate",
            "--trials",
            "100",
            "--bets",
            "15",
            "--pool-races",
            "60",
            "--stake",
            "10",
            "--bet-type",
            "place",
            "--only-bet",
            "--export-json",
            str(out_json),
        ]
    )
    assert code == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "monte_carlo"
    assert data["bet_type"] == "place"
    assert data["only_bet_signal"] is True


def test_api_simulate_endpoint(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "sim_test.db")
    client = TestClient(app)
    resp = client.get(
        "/simulate",
        params={
            "trials": 100,
            "bets": 15,
            "pool_races": 60,
            "stake": 10,
            "bet_type": "place",
            "only_bet": "true",
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["mode"] == "monte_carlo"
    assert payload["bet_type"] == "place"
    assert payload["only_bet_signal"] is True
    assert payload["races_evaluated"] == 60


def test_cli_analyze_print_notification(capsys) -> None:
    code = cli_main(["analyze", "--provider", "mock", "--strategy", "win", "--print-notification"])
    assert code == 0
    captured = capsys.readouterr().out
    assert "【HKJC 賽前提醒" in captured
    assert "★ 首選：" in captured
    assert "副選/配腳 #2：" in captured
    assert "模擬估算勝率 (Simulation)" in captured


def test_cli_analyze_multi_race_meeting_notification(tmp_path: Path, capsys) -> None:
    csv_file = tmp_path / "meeting.csv"
    csv_file.write_text(
        "\n".join(
            [
                "race_id,race_date,venue,distance_m,horse_no,horse_name,jockey_trainer,win_odds,place_odds,form_score,jt_score,draw,weight_lbs",
                "HV_20270106_R01,2027-01-06,HV,1200,1,StrongFav1,Purton/Size,2.4,1.3,90,92,2,128",
                "HV_20270106_R01,2027-01-06,HV,1200,2,Backup1,Teetan/Cruz,5.2,1.9,76,75,4,124",
                "HV_20270106_R01,2027-01-06,HV,1200,3,Mid1,Ho/Lui,9.0,2.7,66,68,7,120",
                "HV_20270106_R01,2027-01-06,HV,1200,4,Long1,Wong/Fownes,20.0,5.0,55,58,10,118",
                "HV_20270106_R05,2027-01-06,HV,1650,1,StrongFav5,Bowman/Hayes,2.5,1.3,89,90,3,127",
                "HV_20270106_R05,2027-01-06,HV,1650,2,Backup5,Badal/Ng,5.5,2.0,74,76,5,123",
                "HV_20270106_R05,2027-01-06,HV,1650,3,Mid5,Chung/Yip,10.0,2.9,65,67,8,120",
                "HV_20270106_R05,2027-01-06,HV,1650,4,Long5,Leung/Man,22.0,5.2,52,55,11,117",
            ]
        ),
        encoding="utf-8",
    )
    code = cli_main(
        ["analyze", "--provider", "csv", "--input", str(csv_file), "--strategy", "win", "--print-notification"]
    )
    assert code == 0
    captured = capsys.readouterr().out
    assert "【HKJC 賽前提醒｜全場總覽】" in captured
    assert "HV_20270106_R01" in captured
    assert "HV_20270106_R05" in captured
    assert "StrongFav1" in captured
    assert "Backup1" in captured
    assert "StrongFav5" in captured
    assert "Backup5" in captured
