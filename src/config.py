"""Configuration models and YAML loader for HKJC Predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

ModelMode = Literal["benter_log_anchor", "softmax_zscore"]


class ModelWeights(BaseModel):
    form: float = 0.40
    market: float = 0.30
    jockey: float = 0.18
    draw: float = 0.12

    def normalized(self) -> tuple[float, float, float, float]:
        """Return (form, market, jockey, draw) weights normalized to sum to 1.0."""
        raw = [max(0.0, self.form), max(0.0, self.market), max(0.0, self.jockey), max(0.0, self.draw)]
        total = sum(raw)
        if total <= 0.0:
            return (0.40, 0.30, 0.18, 0.12)
        return tuple(w / total for w in raw)  # type: ignore[return-value]

    def normalized_fundamentals(self) -> tuple[float, float, float]:
        """Return (form, jockey, draw) weights normalized to sum to 1.0 for log-anchor residual."""
        raw = [max(0.0, self.form), max(0.0, self.jockey), max(0.0, self.draw)]
        total = sum(raw)
        if total <= 0.0:
            return (0.57, 0.26, 0.17)
        return tuple(w / total for w in raw)  # type: ignore[return-value]


class DrawWeightFormulaConfig(BaseModel):
    base_score: float = 50.0
    draw_reference: int = 8
    draw_coefficient: float = 2.2
    weight_reference: int = 126
    weight_coefficient: float = 0.9


class ModelConfig(BaseModel):
    mode: ModelMode = "benter_log_anchor"
    market_alpha: float = 1.08
    fundamental_beta: float = 0.05
    place_odds_beta: float = 0.06
    movement_beta: float = 0.05
    auto_straight_course_draw: bool = True
    temperature: float = 1.15
    weights: ModelWeights = Field(default_factory=ModelWeights)
    draw_weight_formula: DrawWeightFormulaConfig = Field(default_factory=DrawWeightFormulaConfig)


class ConvictionConfig(BaseModel):
    high_min_top_prob: float = 0.30
    high_min_prob_margin: float = 0.10
    medium_min_top_prob: float = 0.24
    max_debutants: int = 2
    min_win_odds_value: float = 1.8


class StakingConfig(BaseModel):
    default_bankroll_hkd: float = 10000.0
    default_kelly_fraction: float = 0.25
    max_bet_fraction: float = 0.25
    stake_rounding_hkd: int = 10


class OddsMovementConfig(BaseModel):
    steamer_threshold: float = -0.20
    drifter_threshold: float = 0.25


class StorageConfig(BaseModel):
    sqlite_path: str = "data/snapshots.db"


class HKJCAdapterConfig(BaseModel):
    timeout_seconds: float = 10.0
    max_retries: int = 3
    min_request_interval_seconds: float = 1.5
    cache_dir: str = "data/cache"


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    conviction: ConvictionConfig = Field(default_factory=ConvictionConfig)
    staking: StakingConfig = Field(default_factory=StakingConfig)
    odds_movement: OddsMovementConfig = Field(default_factory=OddsMovementConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    hkjc_adapter: HKJCAdapterConfig = Field(default_factory=HKJCAdapterConfig)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """Load application configuration from a YAML file, falling back to defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(data)
