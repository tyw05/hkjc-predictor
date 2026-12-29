"""Core probability, overround removal, EV, and fractional Kelly calculation engine."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.config import AppConfig, load_config
from src.models import MovementTag, Prediction, Race, Runner, RunnerPrediction, StrategyType


def _zscore(values: np.ndarray) -> np.ndarray:
    """Standardize a 1D array using z-score; fallback std to 1.0 when variance is zero."""
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std == 0.0 or not np.isfinite(std):
        std = 1.0
    return (arr - mean) / std


def _classify_movement(
    win_odds: float,
    open_odds: Optional[float],
    steamer_threshold: float,
    drifter_threshold: float,
) -> tuple[Optional[float], MovementTag]:
    """Compute percentage odds movement and classify as steamer, drifter, or stable."""
    if open_odds is None or open_odds <= 0.0:
        return None, "stable"

    delta = (win_odds - open_odds) / open_odds
    movement_pct = round(delta * 100.0, 2)
    if delta <= steamer_threshold:
        return movement_pct, "steamer"
    if delta >= drifter_threshold:
        return movement_pct, "drifter"
    return movement_pct, "stable"


def _build_reason(
    runner: Runner,
    edge_pct: float,
    ev_pct: float,
    movement_tag: MovementTag,
    draw_ref: int,
) -> str:
    """Generate a concise Cantonese/Traditional Chinese analytical summary for a runner."""
    highlights: list[str] = []

    if edge_pct >= 5.0 and ev_pct > 0:
        highlights.append("模型勝率顯著高於市場去水勝率，具備正期望值")
    elif ev_pct > 0:
        highlights.append("具備正期望值優勢")
    elif edge_pct >= 0:
        highlights.append("模型勝率略高於市場預期但賠率偏緊")
    else:
        highlights.append("市場賠率低於模型合理值，期望值偏負")

    if runner.draw <= min(4, draw_ref):
        highlights.append("排內檔有利")
    elif runner.draw >= 10:
        highlights.append("排外檔形勢較蝕")

    if movement_tag == "steamer":
        highlights.append("臨場熱錢落飛追捧（steamer）")
    elif movement_tag == "drifter":
        highlights.append("臨場升賠轉冷（drifter）")

    if runner.form_score >= 85 and runner.jt_score >= 85:
        highlights.append("往績與騎練組合俱佳")

    return "，".join(highlights) + "。"


def analyze_race(
    race: Race,
    strategy: StrategyType = "ev",
    bankroll: Optional[float] = None,
    kelly_multiplier: Optional[float] = None,
    config: Optional[AppConfig] = None,
) -> Prediction:
    """Analyze a single race card and compute market fair probabilities, model probabilities, EV, and Kelly stakes."""
    cfg = config or load_config()
    effective_bankroll = float(bankroll if bankroll is not None else cfg.staking.default_bankroll_hkd)
    effective_kelly = float(
        kelly_multiplier if kelly_multiplier is not None else cfg.staking.default_kelly_fraction
    )
    if effective_bankroll < 0:
        raise ValueError("bankroll must be non-negative.")
    if effective_kelly < 0:
        raise ValueError("kelly_multiplier must be non-negative.")

    # Step 1: Filter out non-starters and invalid odds (win_odds <= 1.0)
    valid_runners = [r for r in race.runners if not r.non_starter and r.win_odds > 1.0]
    excluded_count = len(race.runners) - len(valid_runners)

    if not valid_runners:
        return Prediction(
            race_id=race.race_id,
            race_date=race.race_date,
            venue=race.venue,
            distance_m=race.distance_m,
            market_overround=0.0,
            takeout_pct=0.0,
            strategy=strategy,
            bankroll_hkd=effective_bankroll,
            kelly_multiplier=effective_kelly,
            active_runner_count=0,
            excluded_runner_count=excluded_count,
            best_pick=None,
            runners=[],
        )

    # Step 2: Proportional normalization (remove HKJC overround)
    win_odds = np.array([r.win_odds for r in valid_runners], dtype=float)
    raw_implied = 1.0 / win_odds
    overround = float(np.sum(raw_implied))
    takeout = 1.0 - (1.0 / overround)
    fair_market_probs = raw_implied / overround

    # Step 4: Model comprehensive win probability (Benter-style Softmax)
    dw = cfg.model.draw_weight_formula
    form_scores = np.array([r.form_score for r in valid_runners], dtype=float)
    jt_scores = np.array([r.jt_score for r in valid_runners], dtype=float)
    draws = np.array([r.draw for r in valid_runners], dtype=float)
    weights = np.array([r.weight_lbs for r in valid_runners], dtype=float)

    draw_weight_scores = (
        dw.base_score
        + (dw.draw_reference - draws) * dw.draw_coefficient
        + (dw.weight_reference - weights) * dw.weight_coefficient
    )

    # Market log-odds signal with clamping to avoid log(0) / division by zero
    p_num = np.maximum(fair_market_probs, 0.001)
    p_den = 1.0 - np.minimum(fair_market_probs, 0.999)
    market_log_odds = np.log(p_num / p_den)

    z_form = _zscore(form_scores)
    z_jt = _zscore(jt_scores)
    z_draw = _zscore(draw_weight_scores)
    z_market = _zscore(market_log_odds)

    w_form, w_market, w_jockey, w_draw = cfg.model.weights.normalized()
    temperature = cfg.model.temperature
    utilities = temperature * (
        w_form * z_form + w_jockey * z_jt + w_draw * z_draw + w_market * z_market
    )

    # Numerically stable softmax
    shifted_u = utilities - float(np.max(utilities))
    exp_u = np.exp(shifted_u)
    model_probs = exp_u / float(np.sum(exp_u))

    # Step 3 & Step 5: Odds movement, Edge, EV, and Fractional Kelly staking
    max_bet_fraction = cfg.staking.max_bet_fraction
    step = max(1, int(cfg.staking.stake_rounding_hkd))
    max_allowed_stake = int(math.floor((effective_bankroll * max_bet_fraction) / step) * step)

    predictions: list[RunnerPrediction] = []
    for idx, runner in enumerate(valid_runners):
        p_mkt = float(fair_market_probs[idx])
        p_model = float(model_probs[idx])
        odds = float(runner.win_odds)

        edge = p_model - p_mkt
        ev = (p_model * odds) - 1.0

        b = odds - 1.0
        if ev <= 0.0 or b <= 0.0:
            kelly_frac = 0.0
            kelly_stake_hkd = 0
        else:
            full_kelly = max(0.0, (p_model * b - (1.0 - p_model)) / b)
            kelly_frac = min(max_bet_fraction, full_kelly * effective_kelly)
            rounded_stake = int(round((effective_bankroll * kelly_frac) / step) * step)
            kelly_stake_hkd = min(rounded_stake, max_allowed_stake)

        movement_pct, movement_tag = _classify_movement(
            win_odds=odds,
            open_odds=runner.open_odds,
            steamer_threshold=cfg.odds_movement.steamer_threshold,
            drifter_threshold=cfg.odds_movement.drifter_threshold,
        )

        edge_pct = round(edge * 100.0, 2)
        ev_pct = round(ev * 100.0, 2)
        reason = _build_reason(
            runner=runner,
            edge_pct=edge_pct,
            ev_pct=ev_pct,
            movement_tag=movement_tag,
            draw_ref=dw.draw_reference,
        )

        predictions.append(
            RunnerPrediction(
                horse_no=runner.horse_no,
                horse_name=runner.horse_name,
                jockey_trainer=runner.jockey_trainer,
                draw=runner.draw,
                weight_lbs=runner.weight_lbs,
                form_score=runner.form_score,
                jt_score=runner.jt_score,
                win_odds=odds,
                open_odds=runner.open_odds,
                fair_market_prob=p_mkt,
                model_prob=p_model,
                edge_pct=edge_pct,
                ev_pct=ev_pct,
                kelly_fraction=round(kelly_frac, 6),
                kelly_stake_hkd=kelly_stake_hkd,
                odds_movement_pct=movement_pct,
                movement_tag=movement_tag,
                reason=reason,
            )
        )

    # Rank runners according to strategy
    if strategy == "win":
        predictions.sort(key=lambda r: (-r.model_prob, -r.ev_pct, r.horse_no))
    elif strategy == "kelly":
        predictions.sort(key=lambda r: (-r.kelly_fraction, -r.ev_pct, -r.model_prob, r.horse_no))
    else:  # "ev"
        predictions.sort(key=lambda r: (-r.ev_pct, -r.model_prob, r.horse_no))

    best_pick = predictions[0] if predictions else None

    return Prediction(
        race_id=race.race_id,
        race_date=race.race_date,
        venue=race.venue,
        distance_m=race.distance_m,
        market_overround=round(overround, 4),
        takeout_pct=round(takeout * 100.0, 2),
        strategy=strategy,
        bankroll_hkd=effective_bankroll,
        kelly_multiplier=effective_kelly,
        active_runner_count=len(valid_runners),
        excluded_runner_count=excluded_count,
        best_pick=best_pick,
        runners=predictions,
    )
