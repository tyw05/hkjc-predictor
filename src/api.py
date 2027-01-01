"""FastAPI service exposing race analysis, CSV upload analysis, and odds snapshot history."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import AppConfig, load_config
from src.engine import analyze_race
from src.models import Prediction, StrategyType
from src.providers.csv_provider import CsvRaceProvider, parse_races_from_csv_bytes
from src.providers.hkjc_adapter import HKJCLiveAdapter
from src.providers.mock_provider import MockRaceProvider
from src.simulator import BetType, SimulationResult, run_monte_carlo_simulation
from src.storage import SnapshotStore


def create_app(
    config: Optional[AppConfig] = None,
    db_path: Optional[str | Path] = None,
) -> FastAPI:
    """Create and configure the FastAPI application (factory pattern for clean testing)."""
    app_config = config or load_config()
    effective_db_path = db_path if db_path is not None else app_config.storage.sqlite_path
    store = SnapshotStore(effective_db_path)

    app = FastAPI(
        title="HKJC Predictor API",
        description="HKJC 賽馬賠率、市場去水勝率、模型勝率、期望值 (EV) 與分數凱利注碼分析 API",
        version="0.1.0",
    )

    # Enable CORS for standalone HTML / Chart.js or React/Vite dashboards
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "snapshot_count": store.count_snapshots(),
            "tracked_races": store.list_race_ids(),
        }

    @app.get("/analyze", response_model=Prediction)
    def analyze(
        provider: Literal["mock", "csv", "live"] = Query(default="mock"),
        strategy: StrategyType = Query(default="ev"),
        bankroll: float = Query(default=app_config.staking.default_bankroll_hkd, ge=0),
        kelly: float = Query(default=app_config.staking.default_kelly_fraction, ge=0),
        race_id: Optional[str] = Query(default=None),
        input_path: Optional[str] = Query(default="data/sample_race.csv"),
    ) -> Prediction:
        try:
            if provider == "mock":
                data_provider = MockRaceProvider()
            elif provider == "csv":
                if not input_path:
                    raise ValueError("input_path is required when provider='csv'.")
                data_provider = CsvRaceProvider(input_path)
            else:
                data_provider = HKJCLiveAdapter(config=app_config.hkjc_adapter)

            race = data_provider.fetch_race(race_id)
            return analyze_race(
                race=race,
                strategy=strategy,
                bankroll=bankroll,
                kelly_multiplier=kelly,
                config=app_config,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/analyze/csv", response_model=Prediction)
    async def analyze_csv_upload(
        file: UploadFile = File(...),
        strategy: StrategyType = Query(default="ev"),
        bankroll: float = Query(default=app_config.staking.default_bankroll_hkd, ge=0),
        kelly: float = Query(default=app_config.staking.default_kelly_fraction, ge=0),
        race_id: Optional[str] = Query(default=None),
    ) -> Prediction:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        try:
            races = parse_races_from_csv_bytes(content)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

        selected_race = None
        if race_id is None:
            selected_race = races[0]
        else:
            for r in races:
                if r.race_id == race_id:
                    selected_race = r
                    break
        if selected_race is None:
            raise HTTPException(status_code=404, detail=f"Race '{race_id}' not found in uploaded CSV.")

        return analyze_race(
            race=selected_race,
            strategy=strategy,
            bankroll=bankroll,
            kelly_multiplier=kelly,
            config=app_config,
        )

    @app.get("/races/{race_id}/snapshots")
    def race_snapshots(race_id: str) -> dict[str, Any]:
        snapshots = store.get_race_snapshots(race_id)
        by_horse: dict[int, dict[str, Any]] = defaultdict(
            lambda: {"horse_no": 0, "horse_name": "", "series": []}
        )
        for snap in snapshots:
            entry = by_horse[snap.horse_no]
            entry["horse_no"] = snap.horse_no
            entry["horse_name"] = snap.horse_name
            entry["series"].append(
                {
                    "captured_at": snap.captured_at,
                    "minutes_to_post": snap.minutes_to_post,
                    "win_odds": snap.win_odds,
                    "open_odds": snap.open_odds,
                    "non_starter": snap.non_starter,
                }
            )

        return {
            "race_id": race_id,
            "count": len(snapshots),
            "snapshots": [s.model_dump(mode="json") for s in snapshots],
            "by_horse": [by_horse[no] for no in sorted(by_horse.keys())],
        }

    @app.get("/simulate", response_model=SimulationResult)
    def simulate(
        trials: int = Query(default=500, ge=10, le=5000),
        bets: int = Query(default=30, ge=1, le=200),
        pool_races: int = Query(default=200, ge=20, le=1000),
        stake: float = Query(default=10.0, gt=0),
        strategy: StrategyType = Query(default="win"),
        bet_type: BetType = Query(default="win"),
        only_bet: bool = Query(default=False),
        takeout: float = Query(default=18.5, ge=0.0, le=40.0),
        edge: float = Query(default=0.0, ge=0.0, le=1.0),
        seed: int = Query(default=2027),
    ) -> SimulationResult:
        return run_monte_carlo_simulation(
            trials=trials,
            bets_per_trial=bets,
            pool_races=pool_races,
            stake_hkd=stake,
            strategy=strategy,
            bet_type=bet_type,
            only_bet_signal=only_bet,
            takeout_pct=takeout,
            signal_edge=edge,
            seed=seed,
            config=app_config,
        )

    return app


app = create_app()
