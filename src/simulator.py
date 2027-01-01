"""Monte Carlo and historical CSV replay simulator for HKJC Predictor."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.config import AppConfig, load_config
from src.engine import analyze_race
from src.models import Race, Runner, StrategyType
from src.providers.csv_provider import REQUIRED_COLUMNS

BetType = Literal["win", "place"]
SimMode = Literal["monte_carlo", "csv_backtest"]


class SimulationResult(BaseModel):
    """Structured output of a Monte Carlo or historical backtest simulation."""

    mode: SimMode
    strategy: StrategyType
    bet_type: BetType
    only_bet_signal: bool
    stake_hkd: float
    bets_per_trial: int
    trials: int
    takeout_pct: float
    signal_edge: float
    races_evaluated: int
    races_selected: int
    selectivity_pct: float
    hit_rate_pct: float
    avg_bet_odds: float
    flat_roi_pct: float
    max_losing_streak: int
    prob_profit_pct: float
    median_pnl_hkd: float
    p10_pnl_hkd: float
    p90_pnl_hkd: float
    notes: list[str] = Field(default_factory=list)


def _generate_synthetic_race(
    rng: np.random.Generator,
    race_idx: int,
    n_horses: int,
    takeout: float,
    signal_edge: float,
) -> tuple[Race, dict[int, tuple[bool, bool, float, float]]]:
    """Generate a realistic synthetic HKJC race with ground-truth win/place outcomes."""
    overround = 1.0 / max(0.5, 1.0 - takeout)
    draws = rng.permutation(np.arange(1, n_horses + 1))
    weights = rng.integers(115, 136, size=n_horses)

    # Spread variance slightly across races to produce both clear-favorite and wide-open races
    spread = float(rng.uniform(0.75, 1.45))
    public_skill = rng.normal(0.0, spread, size=n_horses)
    private_skill = rng.normal(0.0, 0.80, size=n_horses)

    # When signal_edge == 0, market knows the true ability and form/jt are public-plus-noise
    # When signal_edge > 0, private_skill is partially unpriced by the market and captured by form/jt
    edge = float(np.clip(signal_edge, 0.0, 1.0))
    true_logits = public_skill + edge * private_skill + (8.0 - draws) * 0.025
    market_logits = public_skill + rng.normal(0.0, 0.12, size=n_horses)

    t_exp = np.exp(true_logits - np.max(true_logits))
    true_probs = t_exp / np.sum(t_exp)

    # Sample finishing order without replacement weighted by true_probs (Plackett-Luce)
    finish_order = rng.choice(n_horses, size=n_horses, replace=False, p=true_probs)
    place_cutoff = 3 if n_horses >= 8 else 2
    winner_idx = int(finish_order[0])
    placed_set = set(int(i) for i in finish_order[:place_cutoff])

    m_exp = np.exp(market_logits - np.max(market_logits))
    mkt_probs = m_exp / np.sum(m_exp)
    win_odds = np.maximum(1.15, np.round(1.0 / (mkt_probs * overround), 1))

    # Realistic place odds approximated via Harville-like compression + HKJC takeout
    place_probs_mkt = np.clip(mkt_probs * (2.65 if place_cutoff == 3 else 1.85), 0.04, 0.85)
    place_odds = np.maximum(1.05, np.round(1.0 / (place_probs_mkt * (1.0 + takeout * 0.9)), 1))

    # Fundamental scores reflect public skill + private skill when edge > 0
    form_latent = 0.50 * public_skill + (0.90 * edge) * private_skill + rng.normal(0.0, 0.55, size=n_horses)
    jt_latent = 0.35 * public_skill + (0.65 * edge) * private_skill + rng.normal(0.0, 0.65, size=n_horses)
    form_scores = np.clip(65.0 + form_latent * 11.0, 10.0, 99.0)
    jt_scores = np.clip(65.0 + jt_latent * 11.0, 10.0, 99.0)

    runners: list[Runner] = []
    outcomes: dict[int, tuple[bool, bool, float, float]] = {}
    for i in range(n_horses):
        hno = i + 1
        runners.append(
            Runner(
                horse_no=hno,
                horse_name=f"SimHorse{hno}",
                jockey_trainer="SimJ/SimT",
                win_odds=float(win_odds[i]),
                place_odds=float(place_odds[i]),
                form_score=round(float(form_scores[i]), 2),
                jt_score=round(float(jt_scores[i]), 2),
                draw=int(draws[i]),
                weight_lbs=int(weights[i]),
                is_debut=bool(rng.random() < 0.08),
            )
        )
        outcomes[hno] = (
            i == winner_idx,
            i in placed_set,
            float(win_odds[i]),
            float(place_odds[i]),
        )

    race = Race(
        race_id=f"SIM_R{race_idx:05d}",
        race_date="2027-01-01",
        venue="ST" if race_idx % 2 == 0 else "HV",
        distance_m=1400 if race_idx % 2 == 0 else 1200,
        runners=runners,
    )
    return race, outcomes


def _summarize_bet_pool(
    mode: SimMode,
    strategy: StrategyType,
    bet_type: BetType,
    only_bet_signal: bool,
    stake_hkd: float,
    bets_per_trial: int,
    trials: int,
    takeout_pct: float,
    signal_edge: float,
    races_evaluated: int,
    payouts: list[float],
    hits: list[bool],
    odds_used: list[float],
    seed: int,
) -> SimulationResult:
    n_selected = len(payouts)
    selectivity_pct = round(100.0 * n_selected / max(1, races_evaluated), 2)

    if n_selected == 0:
        return SimulationResult(
            mode=mode,
            strategy=strategy,
            bet_type=bet_type,
            only_bet_signal=only_bet_signal,
            stake_hkd=stake_hkd,
            bets_per_trial=bets_per_trial,
            trials=trials,
            takeout_pct=takeout_pct,
            signal_edge=signal_edge,
            races_evaluated=races_evaluated,
            races_selected=0,
            selectivity_pct=0.0,
            hit_rate_pct=0.0,
            avg_bet_odds=0.0,
            flat_roi_pct=0.0,
            max_losing_streak=0,
            prob_profit_pct=0.0,
            median_pnl_hkd=0.0,
            p10_pnl_hkd=0.0,
            p90_pnl_hkd=0.0,
            notes=["未有符合篩選條件（BET）嘅場次，請放寬門檻或關閉 --only-bet。"],
        )

    pay_arr = np.array(payouts, dtype=float)
    net_arr = pay_arr - stake_hkd
    hit_rate_pct = round(100.0 * sum(hits) / n_selected, 2)
    avg_odds = round(float(np.mean(odds_used)), 2)
    flat_roi_pct = round(100.0 * float(np.sum(net_arr)) / (stake_hkd * n_selected), 2)

    max_lose = cur_lose = 0
    for h in hits:
        if h:
            cur_lose = 0
        else:
            cur_lose += 1
            max_lose = max(max_lose, cur_lose)

    # Bootstrap Monte Carlo over the bet pool to estimate season-level P&L distribution
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_selected, size=(trials, bets_per_trial))
    trial_pnl = np.sum(net_arr[idx], axis=1)
    prob_profit = round(100.0 * float(np.mean(trial_pnl > 0.0)), 1)
    p10, p50, p90 = [round(float(v), 1) for v in np.percentile(trial_pnl, [10, 50, 90])]

    notes = []
    if signal_edge == 0.0 and mode == "monte_carlo":
        notes.append("無私家優勢（edge=0）基準模擬：反映馬會抽水下嘅真實期望與波幅。")
    elif signal_edge > 0.0 and mode == "monte_carlo":
        notes.append(f"加入自訂基本面優勢（edge={signal_edge:.2f}）：測試有真實資訊優勢時嘅回報。")
    if only_bet_signal:
        notes.append("已啟用 BET 高信心場次篩選，只落注高把握場次。")

    return SimulationResult(
        mode=mode,
        strategy=strategy,
        bet_type=bet_type,
        only_bet_signal=only_bet_signal,
        stake_hkd=stake_hkd,
        bets_per_trial=bets_per_trial,
        trials=trials,
        takeout_pct=round(takeout_pct, 2),
        signal_edge=round(signal_edge, 2),
        races_evaluated=races_evaluated,
        races_selected=n_selected,
        selectivity_pct=selectivity_pct,
        hit_rate_pct=hit_rate_pct,
        avg_bet_odds=avg_odds,
        flat_roi_pct=flat_roi_pct,
        max_losing_streak=max_lose,
        prob_profit_pct=prob_profit,
        median_pnl_hkd=p50,
        p10_pnl_hkd=p10,
        p90_pnl_hkd=p90,
        notes=notes,
    )


def run_monte_carlo_simulation(
    trials: int = 1000,
    bets_per_trial: int = 30,
    pool_races: int = 300,
    stake_hkd: float = 10.0,
    strategy: StrategyType = "win",
    bet_type: BetType = "win",
    only_bet_signal: bool = False,
    takeout_pct: float = 18.5,
    signal_edge: float = 0.0,
    seed: int = 2027,
    config: Optional[AppConfig] = None,
) -> SimulationResult:
    """Run an offline Monte Carlo simulation of synthetic HKJC races through analyze_race."""
    cfg = config or load_config()
    rng = np.random.default_rng(seed)
    takeout = float(np.clip(takeout_pct / 100.0, 0.0, 0.40))

    payouts: list[float] = []
    hits: list[bool] = []
    odds_used: list[float] = []

    for idx in range(pool_races):
        n_horses = int(rng.choice([10, 12, 12, 14]))
        race, outcomes = _generate_synthetic_race(
            rng=rng,
            race_idx=idx + 1,
            n_horses=n_horses,
            takeout=takeout,
            signal_edge=signal_edge,
        )
        pred = analyze_race(race, strategy=strategy, config=cfg)
        if pred.best_pick is None:
            continue
        if only_bet_signal and pred.action_signal != "BET":
            continue

        won, placed, w_odds, p_odds = outcomes[pred.best_pick.horse_no]
        if bet_type == "place":
            payouts.append(stake_hkd * p_odds if placed else 0.0)
            hits.append(placed)
            odds_used.append(p_odds)
        else:
            payouts.append(stake_hkd * w_odds if won else 0.0)
            hits.append(won)
            odds_used.append(w_odds)

    return _summarize_bet_pool(
        mode="monte_carlo",
        strategy=strategy,
        bet_type=bet_type,
        only_bet_signal=only_bet_signal,
        stake_hkd=stake_hkd,
        bets_per_trial=bets_per_trial,
        trials=trials,
        takeout_pct=takeout_pct,
        signal_edge=signal_edge,
        races_evaluated=pool_races,
        payouts=payouts,
        hits=hits,
        odds_used=odds_used,
        seed=seed + 1,
    )


def run_csv_backtest_simulation(
    csv_path: str | Path,
    trials: int = 1000,
    bets_per_trial: int = 30,
    stake_hkd: float = 10.0,
    strategy: StrategyType = "win",
    bet_type: BetType = "win",
    only_bet_signal: bool = False,
    seed: int = 2027,
    config: Optional[AppConfig] = None,
) -> SimulationResult:
    """Replay a historical CSV containing actual outcomes ('won' and/or 'result' columns)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Backtest CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    if "won" not in df.columns and "result" not in df.columns:
        raise ValueError("Backtest CSV must include a 'won' (0/1) or 'result' (finish position) column.")

    cfg = config or load_config()
    payouts: list[float] = []
    hits: list[bool] = []
    odds_used: list[float] = []
    takeouts: list[float] = []
    races_evaluated = 0

    for race_id, grp in df.groupby("race_id", sort=False):
        runners: list[Runner] = []
        outcomes: dict[int, tuple[bool, bool, float, Optional[float]]] = {}
        field_size = len(grp)
        place_cutoff = 3 if field_size >= 8 else 2

        first_row = grp.iloc[0]
        for _, row in grp.iterrows():
            hno = int(row["horse_no"])
            open_o = None if ("open_odds" not in grp.columns or pd.isna(row["open_odds"])) else float(row["open_odds"])
            place_o = None if ("place_odds" not in grp.columns or pd.isna(row["place_odds"])) else float(row["place_odds"])
            non_starter = False if ("non_starter" not in grp.columns or pd.isna(row["non_starter"])) else bool(row["non_starter"])
            is_debut = False if ("is_debut" not in grp.columns or pd.isna(row["is_debut"])) else bool(row["is_debut"])

            runners.append(
                Runner(
                    horse_no=hno,
                    horse_name=str(row["horse_name"]).strip(),
                    jockey_trainer=str(row["jockey_trainer"]).strip(),
                    win_odds=float(row["win_odds"]),
                    open_odds=open_o,
                    place_odds=place_o,
                    form_score=float(row["form_score"]),
                    jt_score=float(row["jt_score"]),
                    draw=int(row["draw"]),
                    weight_lbs=int(row["weight_lbs"]),
                    non_starter=non_starter,
                    is_debut=is_debut,
                )
            )
            if "result" in grp.columns and not pd.isna(row["result"]):
                finish_pos = int(row["result"])
                won = finish_pos == 1
                placed = finish_pos <= place_cutoff
            else:
                won = bool(int(row["won"]) == 1)
                placed = won
            outcomes[hno] = (won, placed, float(row["win_odds"]), place_o)

        race = Race(
            race_id=str(race_id),
            race_date=str(first_row["race_date"]),
            venue=str(first_row["venue"]).strip().upper(),
            distance_m=int(first_row["distance_m"]),
            runners=runners,
        )
        races_evaluated += 1
        pred = analyze_race(race, strategy=strategy, config=cfg)
        if pred.best_pick is None:
            continue
        takeouts.append(pred.takeout_pct)
        if only_bet_signal and pred.action_signal != "BET":
            continue

        won, placed, w_odds, p_odds = outcomes[pred.best_pick.horse_no]
        if bet_type == "place":
            if p_odds is None or p_odds <= 1.0:
                continue
            payouts.append(stake_hkd * p_odds if placed else 0.0)
            hits.append(placed)
            odds_used.append(p_odds)
        else:
            payouts.append(stake_hkd * w_odds if won else 0.0)
            hits.append(won)
            odds_used.append(w_odds)

    mean_takeout = float(np.mean(takeouts)) if takeouts else 18.5
    return _summarize_bet_pool(
        mode="csv_backtest",
        strategy=strategy,
        bet_type=bet_type,
        only_bet_signal=only_bet_signal,
        stake_hkd=stake_hkd,
        bets_per_trial=bets_per_trial,
        trials=trials,
        takeout_pct=mean_takeout,
        signal_edge=0.0,
        races_evaluated=races_evaluated,
        payouts=payouts,
        hits=hits,
        odds_used=odds_used,
        seed=seed,
    )


def format_simulation_report(result: SimulationResult) -> str:
    """Format SimulationResult as a readable terminal report."""
    bar = "=" * 88
    budget = result.stake_hkd * result.bets_per_trial
    lines = [
        bar,
        f"HKJC 模擬回測報告 | 模式: {result.mode.upper()} | 策略: {result.strategy.upper()} | 玩法: {result.bet_type.upper()}",
        f"條件: {'只買 BET 高信心場' if result.only_bet_signal else '全部場次'} | "
        f"每注: HK${result.stake_hkd:,.0f} | 抽水: {result.takeout_pct:.2f}% | 模擬優勢(edge): {result.signal_edge:.2f}",
        bar,
        f"評估場次: {result.races_evaluated:,} 場 | 符合出手: {result.races_selected:,} 場 ({result.selectivity_pct:.1f}%)",
        f"命中率 (Hit Rate): {result.hit_rate_pct:.2f}% | 平均賠率: {result.avg_bet_odds:.2f} 倍 | 平注 ROI: {result.flat_roi_pct:+.2f}%",
        f"最長連輸紀錄: {result.max_losing_streak} 場",
        "-" * 88,
        f"蒙地卡羅分佈 ({result.trials:,} 次 × {result.bets_per_trial} 注 = 總預算 HK${budget:,.0f}):",
        f"  完場有錢賺機率: {result.prob_profit_pct:.1f}%",
        f"  損益中位數 (Median P&L): HK${result.median_pnl_hkd:+,.1f}",
        f"  10%–90% 損益區間: [HK${result.p10_pnl_hkd:+,.1f}, HK${result.p90_pnl_hkd:+,.1f}]",
    ]
    if result.notes:
        lines.append("-" * 88)
        for note in result.notes:
            lines.append(f"  • {note}")
    lines.append(bar)
    return "\n".join(lines)
