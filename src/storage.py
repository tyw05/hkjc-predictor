"""SQLite time-series storage for HKJC odds snapshots."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.models import Race, Snapshot


class SnapshotStore:
    """Persists and queries point-in-time odds snapshots in SQLite."""

    def __init__(self, db_path: str | Path = "data/snapshots.db") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS odds_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    minutes_to_post INTEGER,
                    horse_no INTEGER NOT NULL,
                    horse_name TEXT NOT NULL,
                    win_odds REAL NOT NULL,
                    open_odds REAL,
                    non_starter INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_snapshots_race_time
                ON odds_snapshots (race_id, captured_at, horse_no)
                """
            )
            conn.commit()

    def record_race_snapshot(
        self,
        race: Race,
        minutes_to_post: Optional[int] = None,
        captured_at: Optional[str] = None,
    ) -> int:
        """Record all runners of a race as a single point-in-time snapshot. Returns row count inserted."""
        timestamp = captured_at or datetime.now(timezone.utc).isoformat()
        rows = [
            (
                race.race_id,
                timestamp,
                minutes_to_post,
                runner.horse_no,
                runner.horse_name,
                float(runner.win_odds),
                float(runner.open_odds) if runner.open_odds is not None else None,
                1 if runner.non_starter else 0,
            )
            for runner in race.runners
        ]
        if not rows:
            return 0

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO odds_snapshots (
                    race_id, captured_at, minutes_to_post,
                    horse_no, horse_name, win_odds, open_odds, non_starter
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def get_race_snapshots(self, race_id: str) -> list[Snapshot]:
        """Fetch all odds snapshots for a given race ordered chronologically."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT id, race_id, captured_at, minutes_to_post,
                       horse_no, horse_name, win_odds, open_odds, non_starter
                FROM odds_snapshots
                WHERE race_id = ?
                ORDER BY captured_at ASC, horse_no ASC
                """,
                (race_id,),
            )
            rows = cursor.fetchall()

        return [
            Snapshot(
                id=row["id"],
                race_id=row["race_id"],
                captured_at=row["captured_at"],
                minutes_to_post=row["minutes_to_post"],
                horse_no=row["horse_no"],
                horse_name=row["horse_name"],
                win_odds=row["win_odds"],
                open_odds=row["open_odds"],
                non_starter=bool(row["non_starter"]),
            )
            for row in rows
        ]

    def get_opening_odds_map(self, race_id: str) -> dict[int, float]:
        """Return earliest recorded win_odds per horse_no for a race (useful when open_odds is absent)."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT horse_no, win_odds
                FROM odds_snapshots
                WHERE race_id = ? AND non_starter = 0 AND win_odds > 1.0
                ORDER BY captured_at ASC, id ASC
                """,
                (race_id,),
            )
            rows = cursor.fetchall()

        opening: dict[int, float] = {}
        for row in rows:
            horse_no = int(row["horse_no"])
            if horse_no not in opening:
                opening[horse_no] = float(row["win_odds"])
        return opening

    def list_race_ids(self) -> list[str]:
        """List distinct race_ids stored in the database."""
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT DISTINCT race_id FROM odds_snapshots ORDER BY race_id ASC"
            )
            return [str(row["race_id"]) for row in cursor.fetchall()]

    def count_snapshots(self) -> int:
        """Return total number of snapshot rows stored."""
        with self._connect() as conn:
            cursor = conn.execute("SELECT COUNT(*) AS cnt FROM odds_snapshots")
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
