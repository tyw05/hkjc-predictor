"""Pydantic schemas for races, runners, odds snapshots, and prediction outputs."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

StrategyType = Literal["ev", "win", "kelly"]
MovementTag = Literal["steamer", "drifter", "stable"]


class Runner(BaseModel):
    """Single horse entry in a race."""

    horse_no: int = Field(..., ge=1, le=24, description="Saddlecloth number (1-14 standard HKJC)")
    horse_name: str = Field(..., min_length=1)
    jockey_trainer: str = Field(..., min_length=1)
    win_odds: float = Field(..., description="Latest win odds; runners with <= 1.0 are excluded by engine")
    open_odds: Optional[float] = Field(default=None, description="Opening win odds for movement detection")
    form_score: float = Field(..., ge=0.0, le=100.0)
    jt_score: float = Field(..., ge=0.0, le=100.0)
    draw: int = Field(..., ge=1, le=24)
    weight_lbs: int = Field(..., ge=90, le=160)
    non_starter: bool = Field(default=False)

    @field_validator("open_odds", mode="before")
    @classmethod
    def _empty_open_odds_to_none(cls, value: object) -> object:
        if value is None or value == "":
            return None
        try:
            fval = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return value
        if fval != fval:  # NaN check
            return None
        return fval

    @field_validator("non_starter", mode="before")
    @classmethod
    def _parse_non_starter(cls, value: object) -> bool:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            if value != value:  # NaN
                return False
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "y", "scratched", "ns"}:
                return True
            if normalized in {"false", "0", "no", "n", ""}:
                return False
        return bool(value)


class Race(BaseModel):
    """Complete race card with metadata and runners."""

    race_id: str = Field(..., min_length=1)
    race_date: str = Field(..., min_length=1, description="Race date in YYYY-MM-DD format")
    venue: str = Field(..., min_length=1, description="Venue code: ST (Sha Tin) or HV (Happy Valley)")
    distance_m: int = Field(..., gt=0, description="Race distance in meters")
    runners: list[Runner] = Field(default_factory=list)


class Snapshot(BaseModel):
    """Point-in-time odds snapshot for a runner in a race."""

    id: Optional[int] = None
    race_id: str
    captured_at: str
    minutes_to_post: Optional[int] = None
    horse_no: int
    horse_name: str
    win_odds: float
    open_odds: Optional[float] = None
    non_starter: bool = False


class RunnerPrediction(BaseModel):
    """Evaluated metrics for an active runner."""

    horse_no: int
    horse_name: str
    jockey_trainer: str
    draw: int
    weight_lbs: int
    form_score: float
    jt_score: float
    win_odds: float
    open_odds: Optional[float] = None
    fair_market_prob: float
    model_prob: float
    edge_pct: float
    ev_pct: float
    kelly_fraction: float
    kelly_stake_hkd: int
    odds_movement_pct: Optional[float] = None
    movement_tag: MovementTag = "stable"
    reason: str


class Prediction(BaseModel):
    """Full race analysis output matching the JSON specification."""

    race_id: str
    race_date: str
    venue: str
    distance_m: int
    market_overround: float
    takeout_pct: float
    strategy: StrategyType
    bankroll_hkd: float
    kelly_multiplier: float
    active_runner_count: int
    excluded_runner_count: int
    best_pick: Optional[RunnerPrediction] = None
    runners: list[RunnerPrediction] = Field(default_factory=list)
