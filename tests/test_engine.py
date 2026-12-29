"""Unit tests for the core HKJC probability, EV, and Kelly staking engine."""

from __future__ import annotations

import math

import pytest

from src.config import AppConfig, ModelConfig, ModelWeights
from src.engine import analyze_race
from src.models import Race, Runner
from src.providers.mock_provider import MockRaceProvider


def _make_runner(
    horse_no: int,
    horse_name: str = "Horse",
    win_odds: float = 5.0,
    open_odds: float | None = 5.0,
    form_score: float = 75.0,
    jt_score: float = 75.0,
    draw: int = 5,
    weight_lbs: int = 126,
    non_starter: bool = False,
) -> Runner:
    return Runner(
        horse_no=horse_no,
        horse_name=f"{horse_name}{horse_no}",
        jockey_trainer="潘頓/蔡約翰",
        win_odds=win_odds,
        open_odds=open_odds,
        form_score=form_score,
        jt_score=jt_score,
        draw=draw,
        weight_lbs=weight_lbs,
        non_starter=non_starter,
    )


def test_probabilities_normalize_within_1e_minus_6() -> None:
    race = MockRaceProvider().fetch_race("ST_20261229_R03")
    pred = analyze_race(race, strategy="ev", bankroll=10000, kelly_multiplier=0.25)

    fair_sum = sum(r.fair_market_prob for r in pred.runners)
    model_sum = sum(r.model_prob for r in pred.runners)

    assert abs(fair_sum - 1.0) < 1e-6
    assert abs(model_sum - 1.0) < 1e-6
    assert pred.best_pick is not None


def test_non_starters_and_invalid_odds_excluded() -> None:
    race = Race(
        race_id="TEST_NS",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1200,
        runners=[
            _make_runner(1, win_odds=2.5, form_score=80, jt_score=80, draw=2),
            _make_runner(2, win_odds=3.5, form_score=75, jt_score=75, draw=5),
            # Scratched horse with super high scores & high odds that would otherwise dominate best_pick
            _make_runner(3, win_odds=50.0, form_score=100, jt_score=100, draw=1, non_starter=True),
            # Invalid odds <= 1.0
            _make_runner(4, win_odds=1.0, form_score=99, jt_score=99, draw=1, non_starter=False),
        ],
    )

    pred = analyze_race(race, strategy="ev", bankroll=10000, kelly_multiplier=0.25)

    active_nos = {r.horse_no for r in pred.runners}
    assert active_nos == {1, 2}
    assert pred.active_runner_count == 2
    assert pred.excluded_runner_count == 2
    assert pred.best_pick is not None
    assert pred.best_pick.horse_no in {1, 2}

    expected_overround = round((1.0 / 2.5) + (1.0 / 3.5), 4)
    assert pred.market_overround == expected_overround
    expected_takeout = round((1.0 - 1.0 / ((1.0 / 2.5) + (1.0 / 3.5))) * 100.0, 2)
    assert pred.takeout_pct == expected_takeout


def test_single_runner_and_identical_scores_no_zero_division_or_nan() -> None:
    single_race = Race(
        race_id="TEST_SINGLE",
        race_date="2026-12-29",
        venue="HV",
        distance_m=1000,
        runners=[_make_runner(1, win_odds=2.0)],
    )
    pred_single = analyze_race(single_race)
    assert len(pred_single.runners) == 1
    assert math.isfinite(pred_single.runners[0].fair_market_prob)
    assert math.isfinite(pred_single.runners[0].model_prob)
    assert abs(pred_single.runners[0].fair_market_prob - 1.0) < 1e-6
    assert abs(pred_single.runners[0].model_prob - 1.0) < 1e-6

    identical_race = Race(
        race_id="TEST_IDENTICAL",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1400,
        runners=[
            _make_runner(i, win_odds=5.0, form_score=70, jt_score=70, draw=4, weight_lbs=126)
            for i in range(1, 5)
        ],
    )
    pred_id = analyze_race(identical_race)
    assert abs(sum(r.model_prob for r in pred_id.runners) - 1.0) < 1e-6
    for r in pred_id.runners:
        assert math.isfinite(r.model_prob)
        assert math.isfinite(r.ev_pct)
        assert abs(r.model_prob - 0.25) < 1e-6


def test_negative_ev_gives_zero_kelly_and_cap_never_exceeds_25_percent() -> None:
    race = Race(
        race_id="TEST_KELLY",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1600,
        runners=[
            # Huge positive EV runner to hit cap
            _make_runner(1, win_odds=20.0, form_score=100, jt_score=100, draw=1, weight_lbs=115),
            # Very short odds weak runner -> negative EV
            _make_runner(2, win_odds=1.2, form_score=40, jt_score=40, draw=14, weight_lbs=135),
        ],
    )

    # Test awkward bankroll (1025 * 0.25 = 256.25 -> must not round up to 260!)
    bankroll = 1025.0
    pred = analyze_race(race, strategy="ev", bankroll=bankroll, kelly_multiplier=1.0)

    by_no = {r.horse_no: r for r in pred.runners}
    assert by_no[2].ev_pct <= 0.0
    assert by_no[2].kelly_stake_hkd == 0

    assert by_no[1].ev_pct > 0.0
    assert by_no[1].kelly_stake_hkd <= bankroll * 0.25
    assert by_no[1].kelly_stake_hkd % 10 == 0


def test_odds_movement_classification() -> None:
    race = Race(
        race_id="TEST_MOVE",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1200,
        runners=[
            _make_runner(1, win_odds=4.0, open_odds=5.0),   # -20.0% -> steamer
            _make_runner(2, win_odds=7.5, open_odds=6.0),   # +25.0% -> drifter
            _make_runner(3, win_odds=5.5, open_odds=6.0),   # -8.33% -> stable
            _make_runner(4, win_odds=8.0, open_odds=None),  # None -> stable
        ],
    )
    pred = analyze_race(race)
    by_no = {r.horse_no: r for r in pred.runners}

    assert by_no[1].movement_tag == "steamer"
    assert by_no[1].odds_movement_pct == -20.0
    assert by_no[2].movement_tag == "drifter"
    assert by_no[2].odds_movement_pct == 25.0
    assert by_no[3].movement_tag == "stable"
    assert by_no[4].movement_tag == "stable"
    assert by_no[4].odds_movement_pct is None


def test_strategies_select_expected_best_pick() -> None:
    race = Race(
        race_id="TEST_STRAT",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1400,
        runners=[
            # Highest win prob (favorite), modest/negative EV
            _make_runner(1, win_odds=1.8, form_score=95, jt_score=95, draw=2, weight_lbs=125),
            # Mid odds strong Kelly fraction
            _make_runner(2, win_odds=4.5, form_score=92, jt_score=90, draw=3, weight_lbs=122),
            # Longshot with highest EV% but smaller Kelly fraction than runner 2
            _make_runner(3, win_odds=30.0, form_score=75, jt_score=75, draw=6, weight_lbs=120),
            _make_runner(4, win_odds=12.0, form_score=60, jt_score=60, draw=12, weight_lbs=132),
        ],
    )

    pred_ev = analyze_race(race, strategy="ev")
    pred_win = analyze_race(race, strategy="win")
    pred_kelly = analyze_race(race, strategy="kelly")

    assert pred_ev.best_pick is not None
    assert pred_win.best_pick is not None
    assert pred_kelly.best_pick is not None

    assert pred_ev.best_pick.ev_pct == max(r.ev_pct for r in pred_ev.runners)
    assert pred_win.best_pick.model_prob == max(r.model_prob for r in pred_win.runners)
    assert pred_kelly.best_pick.kelly_fraction == max(r.kelly_fraction for r in pred_kelly.runners)


def test_unnormalized_weights_auto_normalize() -> None:
    race = MockRaceProvider().fetch_race("ST_20261229_R03")
    cfg_default = AppConfig()
    cfg_scaled = AppConfig(
        model=ModelConfig(
            weights=ModelWeights(form=40.0, market=30.0, jockey=18.0, draw=12.0),
        )
    )
    pred1 = analyze_race(race, config=cfg_default)
    pred2 = analyze_race(race, config=cfg_scaled)

    for r1, r2 in zip(pred1.runners, pred2.runners):
        assert r1.horse_no == r2.horse_no
        assert abs(r1.model_prob - r2.model_prob) < 1e-12


def test_all_scratched_race_handled_gracefully() -> None:
    race = Race(
        race_id="TEST_EMPTY",
        race_date="2026-12-29",
        venue="ST",
        distance_m=1200,
        runners=[_make_runner(1, non_starter=True)],
    )
    pred = analyze_race(race)
    assert pred.best_pick is None
    assert pred.runners == []
    assert pred.active_runner_count == 0
    assert pred.excluded_runner_count == 1
