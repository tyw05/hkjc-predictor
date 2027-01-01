"""Local CSV and JSON race card data provider."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.models import Race, Runner
from src.providers.base import RaceDataProvider

REQUIRED_COLUMNS = {
    "race_id",
    "race_date",
    "venue",
    "distance_m",
    "horse_no",
    "horse_name",
    "jockey_trainer",
    "win_odds",
    "form_score",
    "jt_score",
    "draw",
    "weight_lbs",
}


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


def parse_races_from_dataframe(df: pd.DataFrame) -> list[Race]:
    """Convert a pandas DataFrame of race rows into validated Race models."""
    if df.empty:
        raise ValueError("Input CSV contains no runner rows.")

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Missing required CSV columns: {missing_list}")

    races_map: dict[str, Race] = {}
    race_order: list[str] = []

    for idx, row in df.iterrows():
        race_id = str(_clean_value(row["race_id"]) or "").strip()
        if not race_id:
            raise ValueError(f"Row {idx + 1} is missing 'race_id'.")

        race_date = str(_clean_value(row["race_date"]) or "").strip()
        venue = str(_clean_value(row["venue"]) or "").strip().upper()
        distance_m = int(_clean_value(row["distance_m"]))

        open_odds = _clean_value(row["open_odds"]) if "open_odds" in df.columns else None
        place_odds = _clean_value(row["place_odds"]) if "place_odds" in df.columns else None
        non_starter = _clean_value(row["non_starter"]) if "non_starter" in df.columns else False
        is_debut = _clean_value(row["is_debut"]) if "is_debut" in df.columns else False

        runner = Runner(
            horse_no=int(_clean_value(row["horse_no"])),
            horse_name=str(_clean_value(row["horse_name"])).strip(),
            jockey_trainer=str(_clean_value(row["jockey_trainer"])).strip(),
            win_odds=float(_clean_value(row["win_odds"])),
            open_odds=float(open_odds) if open_odds is not None and str(open_odds).strip() != "" else None,
            place_odds=float(place_odds) if place_odds is not None and str(place_odds).strip() != "" else None,
            form_score=float(_clean_value(row["form_score"])),
            jt_score=float(_clean_value(row["jt_score"])),
            draw=int(_clean_value(row["draw"])),
            weight_lbs=int(_clean_value(row["weight_lbs"])),
            non_starter=non_starter if non_starter is not None else False,
            is_debut=is_debut if is_debut is not None else False,
        )

        if race_id not in races_map:
            races_map[race_id] = Race(
                race_id=race_id,
                race_date=race_date,
                venue=venue,
                distance_m=distance_m,
                runners=[],
            )
            race_order.append(race_id)

        races_map[race_id].runners.append(runner)

    return [races_map[rid] for rid in race_order]


def parse_races_from_csv_bytes(content: bytes, encoding: str = "utf-8-sig") -> list[Race]:
    """Parse raw CSV bytes (e.g., uploaded to FastAPI) into Race models."""
    text = content.decode(encoding)
    df = pd.read_csv(io.StringIO(text))
    return parse_races_from_dataframe(df)


def parse_races_from_json_data(payload: Any) -> list[Race]:
    """Parse structured JSON (single Race, list of Races, or flat runner records) into Race models."""
    if isinstance(payload, dict):
        if "races" in payload and isinstance(payload["races"], list):
            return [Race.model_validate(item) for item in payload["races"]]
        if "runners" in payload:
            return [Race.model_validate(payload)]
        raise ValueError("Unsupported JSON object structure for race data.")

    if isinstance(payload, list):
        if not payload:
            raise ValueError("Input JSON list is empty.")
        if isinstance(payload[0], dict) and "runners" in payload[0]:
            return [Race.model_validate(item) for item in payload]
        df = pd.DataFrame(payload)
        return parse_races_from_dataframe(df)

    raise ValueError("Unsupported JSON payload for race data.")


class CsvRaceProvider(RaceDataProvider):
    """Reads local CSV or JSON race card files."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def fetch_races(self) -> list[Race]:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Race data file not found: {self.file_path}")

        suffix = self.file_path.suffix.lower()
        if suffix == ".json":
            with self.file_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return parse_races_from_json_data(payload)

        df = pd.read_csv(self.file_path, encoding="utf-8-sig")
        return parse_races_from_dataframe(df)
