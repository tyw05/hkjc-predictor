"""Command-line interface for HKJC Predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from src.config import AppConfig, load_config
from src.engine import analyze_race
from src.providers.base import RaceDataProvider
from src.providers.csv_provider import CsvRaceProvider
from src.providers.hkjc_adapter import HKJCLiveAdapter
from src.providers.mock_provider import MockRaceProvider
from src.reporter import (
    build_gemini_prompt,
    build_meeting_notification_summary,
    build_notification_summary,
    export_csv,
    export_json,
    format_cli_table,
)
from src.simulator import (
    format_simulation_report,
    run_csv_backtest_simulation,
    run_monte_carlo_simulation,
)
from src.storage import SnapshotStore


def build_provider(
    provider_name: str,
    input_path: Optional[str],
    config: AppConfig,
) -> RaceDataProvider:
    """Instantiate the requested RaceDataProvider."""
    normalized = provider_name.strip().lower()
    if normalized == "mock":
        return MockRaceProvider()
    if normalized == "csv":
        if not input_path:
            raise ValueError("--input is required when --provider csv is selected.")
        return CsvRaceProvider(input_path)
    if normalized == "live":
        return HKJCLiveAdapter(config=config.hkjc_adapter)
    raise ValueError(f"Unsupported provider '{provider_name}'. Choose from: mock, csv, live.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="HKJC 賽馬賠率及勝率分析小工具 (Fair Prob / Softmax Model / EV / Fractional Kelly)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (defaults to project config.yaml).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: analyze
    analyze_cmd = subparsers.add_parser("analyze", help="Analyze a race card and output recommendations.")
    analyze_cmd.add_argument(
        "--provider",
        choices=["mock", "csv", "live"],
        default="mock",
        help="Data source mode (default: mock).",
    )
    analyze_cmd.add_argument(
        "--input",
        type=str,
        default=None,
        help="Local CSV/JSON file path (required when --provider csv).",
    )
    analyze_cmd.add_argument(
        "--race-id",
        type=str,
        default=None,
        help="Specific race_id to analyze (defaults to first race from provider).",
    )
    analyze_cmd.add_argument(
        "--strategy",
        choices=["ev", "win", "kelly"],
        default="ev",
        help="Selection strategy: ev (max EV), win (max model prob), kelly (max Kelly fraction).",
    )
    analyze_cmd.add_argument(
        "--bankroll",
        type=float,
        default=None,
        help="Total bankroll in HKD (defaults to config.yaml value).",
    )
    analyze_cmd.add_argument(
        "--kelly",
        type=float,
        default=None,
        help="Fractional Kelly multiplier, e.g. 0.25 (defaults to config.yaml value).",
    )
    analyze_cmd.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="Optional file path to export analysis result as JSON.",
    )
    analyze_cmd.add_argument(
        "--export-csv",
        type=str,
        default=None,
        help="Optional file path to export ranked runners as CSV.",
    )
    analyze_cmd.add_argument(
        "--print-gemini-prompt",
        action="store_true",
        help="Print a compact summary prompt ready to paste into Gemini for cross-checking.",
    )
    analyze_cmd.add_argument(
        "--print-notification",
        action="store_true",
        help="Print a compact race-day notification card including simulation estimated win/place rates.",
    )

    # Subcommand: snapshot
    snapshot_cmd = subparsers.add_parser(
        "snapshot",
        help="Record point-in-time odds snapshots into SQLite (for T-180/T-60/T-30/T-15/T-0 tracking).",
    )
    snapshot_cmd.add_argument(
        "--provider",
        choices=["mock", "csv", "live"],
        default="csv",
        help="Data source mode (default: csv).",
    )
    snapshot_cmd.add_argument(
        "--input",
        type=str,
        default=None,
        help="Local CSV/JSON file path (required when --provider csv).",
    )
    snapshot_cmd.add_argument(
        "--race-id",
        type=str,
        default=None,
        help="Specific race_id to snapshot (if omitted, snapshots all races from provider).",
    )
    snapshot_cmd.add_argument(
        "--minutes-to-post",
        type=int,
        default=None,
        help="Minutes remaining before post time (e.g., 180, 60, 30, 15, 0).",
    )
    snapshot_cmd.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional SQLite database path (defaults to config.yaml storage.sqlite_path).",
    )

    # Subcommand: history
    history_cmd = subparsers.add_parser(
        "history",
        help="Display stored odds snapshot history for a race from SQLite.",
    )
    history_cmd.add_argument("--race-id", type=str, required=True, help="Race ID to inspect.")
    history_cmd.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional SQLite database path (defaults to config.yaml storage.sqlite_path).",
    )

    # Subcommand: simulate
    sim_cmd = subparsers.add_parser(
        "simulate",
        help="Run offline Monte Carlo or historical CSV replay simulation.",
    )
    sim_cmd.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional historical CSV path containing 'won' or 'result' column (omit for synthetic Monte Carlo).",
    )
    sim_cmd.add_argument(
        "--trials",
        type=int,
        default=1000,
        help="Number of Monte Carlo bootstrap trials (default: 1000).",
    )
    sim_cmd.add_argument(
        "--bets",
        type=int,
        default=30,
        help="Number of bets per simulated trial/season (default: 30).",
    )
    sim_cmd.add_argument(
        "--pool-races",
        type=int,
        default=300,
        help="Synthetic race pool size for Monte Carlo mode (default: 300).",
    )
    sim_cmd.add_argument(
        "--stake",
        type=float,
        default=10.0,
        help="Flat stake per bet in HKD (default: 10.0).",
    )
    sim_cmd.add_argument(
        "--strategy",
        choices=["ev", "win", "kelly"],
        default="win",
        help="Selection strategy (default: win).",
    )
    sim_cmd.add_argument(
        "--bet-type",
        choices=["win", "place"],
        default="win",
        help="Bet pool type: win or place (default: win).",
    )
    sim_cmd.add_argument(
        "--only-bet",
        action="store_true",
        help="Only bet on races flagged with action_signal == 'BET'.",
    )
    sim_cmd.add_argument(
        "--takeout",
        type=float,
        default=18.5,
        help="Synthetic takeout percentage for Monte Carlo mode (default: 18.5).",
    )
    sim_cmd.add_argument(
        "--edge",
        type=float,
        default=0.0,
        help="Synthetic private fundamental signal edge in [0.0, 1.0] (default: 0.0).",
    )
    sim_cmd.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Random seed for reproducible simulation (default: 2027).",
    )
    sim_cmd.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="Optional file path to export simulation result as JSON.",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "analyze":
        provider = build_provider(args.provider, args.input, config)
        race = provider.fetch_race(args.race_id)
        prediction = analyze_race(
            race=race,
            strategy=args.strategy,
            bankroll=args.bankroll,
            kelly_multiplier=args.kelly,
            config=config,
        )
        print(format_cli_table(prediction))

        if args.export_json:
            saved_json = export_json(prediction, Path(args.export_json))
            print(f"[Saved JSON] {saved_json}")

        if args.export_csv:
            saved_csv = export_csv(prediction, Path(args.export_csv))
            print(f"[Saved CSV]  {saved_csv}")

        if args.print_gemini_prompt:
            print("\n" + "=" * 96)
            print("GEMINI 複核摘要 Prompt（可直接複製貼上）")
            print("=" * 96)
            print(build_gemini_prompt(prediction))

        if args.print_notification:
            all_races = [race] if args.race_id else provider.fetch_races()
            if len(all_races) > 1:
                all_predictions = [
                    analyze_race(
                        race=r,
                        strategy=args.strategy,
                        bankroll=args.bankroll,
                        kelly_multiplier=args.kelly,
                        config=config,
                    )
                    for r in all_races
                ]
                only_bet = any(p.action_signal == "BET" for p in all_predictions)
            else:
                all_predictions = [prediction]
                only_bet = prediction.action_signal == "BET"

            sim_win = run_monte_carlo_simulation(
                trials=200,
                bets_per_trial=30,
                pool_races=200,
                stake_hkd=10.0,
                strategy=args.strategy,
                bet_type="win",
                only_bet_signal=only_bet,
                config=config,
            )
            sim_place = run_monte_carlo_simulation(
                trials=200,
                bets_per_trial=30,
                pool_races=200,
                stake_hkd=10.0,
                strategy=args.strategy,
                bet_type="place",
                only_bet_signal=only_bet,
                config=config,
            )
            print("\n" + "=" * 96)
            if len(all_predictions) > 1:
                print(
                    build_meeting_notification_summary(
                        predictions=all_predictions,
                        sim_win_rate_pct=sim_win.hit_rate_pct,
                        sim_place_rate_pct=sim_place.hit_rate_pct,
                        sim_max_losing_streak=sim_win.max_losing_streak,
                    )
                )
            else:
                print(
                    build_notification_summary(
                        prediction=prediction,
                        sim_win_rate_pct=sim_win.hit_rate_pct,
                        sim_place_rate_pct=sim_place.hit_rate_pct,
                        sim_max_losing_streak=sim_win.max_losing_streak,
                    )
                )
            print("=" * 96)

        return 0

    if args.command == "snapshot":
        provider = build_provider(args.provider, args.input, config)
        races = [provider.fetch_race(args.race_id)] if args.race_id else provider.fetch_races()
        db_path = args.db or config.storage.sqlite_path
        store = SnapshotStore(db_path)

        total_inserted = 0
        for race in races:
            inserted = store.record_race_snapshot(race, minutes_to_post=args.minutes_to_post)
            total_inserted += inserted
            mtp_label = f"T-{args.minutes_to_post}m" if args.minutes_to_post is not None else "T-unknown"
            print(f"[Snapshot] {race.race_id} ({mtp_label}): recorded {inserted} runner rows -> {db_path}")

        print(f"Total rows recorded: {total_inserted} (DB total: {store.count_snapshots()})")
        return 0

    if args.command == "history":
        db_path = args.db or config.storage.sqlite_path
        store = SnapshotStore(db_path)
        snapshots = store.get_race_snapshots(args.race_id)
        if not snapshots:
            print(f"No snapshots found for race '{args.race_id}' in {db_path}.")
            return 0
        print(f"Snapshot history for {args.race_id} ({len(snapshots)} records):")
        for snap in snapshots:
            mtp = f"T-{snap.minutes_to_post}m" if snap.minutes_to_post is not None else "N/A"
            print(
                f"  {snap.captured_at} | {mtp:>6} | #{snap.horse_no:>2} {snap.horse_name} "
                f"| odds={snap.win_odds:.2f} (open={snap.open_odds})"
            )
        return 0

    if args.command == "simulate":
        if args.input:
            result = run_csv_backtest_simulation(
                csv_path=args.input,
                trials=args.trials,
                bets_per_trial=args.bets,
                stake_hkd=args.stake,
                strategy=args.strategy,
                bet_type=args.bet_type,
                only_bet_signal=args.only_bet,
                seed=args.seed,
                config=config,
            )
        else:
            result = run_monte_carlo_simulation(
                trials=args.trials,
                bets_per_trial=args.bets,
                pool_races=args.pool_races,
                stake_hkd=args.stake,
                strategy=args.strategy,
                bet_type=args.bet_type,
                only_bet_signal=args.only_bet,
                takeout_pct=args.takeout,
                signal_edge=args.edge,
                seed=args.seed,
                config=config,
            )
        print(format_simulation_report(result))

        if args.export_json:
            out_path = Path(args.export_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[Saved JSON] {out_path}")

        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
