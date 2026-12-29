"""Abstract provider interface for race card and odds ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from src.models import Race


class RaceDataProvider(ABC):
    """Abstract interface isolating race data sources from the calculation engine."""

    @abstractmethod
    def fetch_races(self) -> list[Race]:
        """Return all available races from this data source."""

    def fetch_race(self, race_id: Optional[str] = None) -> Race:
        """Return a specific race by race_id, or the first available race if omitted."""
        races = self.fetch_races()
        if not races:
            raise ValueError("No races available from provider.")
        if race_id is None:
            return races[0]
        for race in races:
            if race.race_id == race_id:
                return race
        available = ", ".join(r.race_id for r in races)
        raise KeyError(f"Race '{race_id}' not found. Available races: {available}")
