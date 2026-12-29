"""Pluggable external API / GraphQL adapter with rate limiting, retries, and local cache fallback.

Note:
- Never hardcode API endpoints or secret tokens in source code.
- Configure via environment variables (HKJC_API_URL, HKJC_API_KEY, HKJC_API_MODE).
- Does not perform automated betting or use HKJC user login credentials.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from src.config import HKJCAdapterConfig
from src.models import Race
from src.providers.base import RaceDataProvider
from src.providers.csv_provider import parse_races_from_json_data

logger = logging.getLogger(__name__)

DEFAULT_GRAPHQL_QUERY = """
query GetRaces($raceId: String) {
  races(raceId: $raceId) {
    race_id
    race_date
    venue
    distance_m
    runners {
      horse_no
      horse_name
      jockey_trainer
      win_odds
      open_odds
      form_score
      jt_score
      draw
      weight_lbs
      non_starter
    }
  }
}
""".strip()

ResponseParser = Callable[[Any], list[Race]]


def default_response_parser(payload: Any) -> list[Race]:
    """Parse REST or GraphQL JSON payloads into validated Race models."""
    if isinstance(payload, dict) and "data" in payload and isinstance(payload["data"], dict):
        data = payload["data"]
        if "races" in data:
            return parse_races_from_json_data(data["races"])
        if "race" in data:
            return parse_races_from_json_data(data["race"])
    return parse_races_from_json_data(payload)


class HKJCLiveAdapter(RaceDataProvider):
    """Pluggable live provider supporting REST / GraphQL endpoints with rate limit, retry, and cache fallback."""

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_mode: Optional[str] = None,
        graphql_query: Optional[str] = None,
        config: Optional[HKJCAdapterConfig] = None,
        response_parser: Optional[ResponseParser] = None,
        http_client: Optional[httpx.Client] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or HKJCAdapterConfig()
        self.api_url = (api_url if api_url is not None else os.getenv("HKJC_API_URL", "")).strip()
        self.api_key = (api_key if api_key is not None else os.getenv("HKJC_API_KEY", "")).strip()
        self.api_mode = (
            api_mode if api_mode is not None else os.getenv("HKJC_API_MODE", "rest")
        ).strip().lower()
        self.graphql_query = graphql_query or os.getenv("HKJC_GRAPHQL_QUERY", DEFAULT_GRAPHQL_QUERY)
        self.response_parser = response_parser or default_response_parser
        self._http_client = http_client
        self._sleep = sleep_fn
        self._last_request_ts: Optional[float] = None

        self.cache_dir = Path(self.config.cache_dir)
        self.cache_file = self.cache_dir / "latest_races.json"

    def _respect_rate_limit(self) -> None:
        """Throttle consecutive outgoing HTTP requests to respect upstream rate limits."""
        min_interval = max(0.0, float(self.config.min_request_interval_seconds))
        if self._last_request_ts is not None and min_interval > 0.0:
            elapsed = time.monotonic() - self._last_request_ts
            remaining = min_interval - elapsed
            if remaining > 0.0:
                self._sleep(remaining)
        self._last_request_ts = time.monotonic()

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "hkjc-predictor/0.1.0 (personal-research-tool)",
        }
        if self.api_key:
            key_header = os.getenv("HKJC_API_KEY_HEADER", "Authorization").strip() or "Authorization"
            if key_header.lower() == "authorization" and not self.api_key.lower().startswith("bearer "):
                headers[key_header] = f"Bearer {self.api_key}"
            else:
                headers[key_header] = self.api_key
        return headers

    def _save_cache(self, races: list[Race]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        serialized = [race.model_dump(mode="json") for race in races]
        with self.cache_file.open("w", encoding="utf-8") as handle:
            json.dump(serialized, handle, ensure_ascii=False, indent=2)

    def _load_cache(self) -> Optional[list[Race]]:
        if not self.cache_file.exists():
            return None
        try:
            with self.cache_file.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return parse_races_from_json_data(payload)
        except Exception as exc:
            logger.warning("Failed to read local adapter cache %s: %s", self.cache_file, exc)
            return None

    def _perform_request(self, client: httpx.Client, race_id: Optional[str] = None) -> Any:
        headers = self._build_headers()
        if self.api_mode == "graphql":
            body: dict[str, Any] = {
                "query": self.graphql_query,
                "variables": {"raceId": race_id},
            }
            response = client.post(self.api_url, json=body, headers=headers)
        else:
            params = {"race_id": race_id} if race_id else None
            response = client.get(self.api_url, params=params, headers=headers)

        response.raise_for_status()
        return response.json()

    def _fetch_live_payload(self, race_id: Optional[str] = None) -> Any:
        max_attempts = max(1, int(self.config.max_retries))
        last_error: Optional[Exception] = None

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.config.timeout_seconds)

        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    self._respect_rate_limit()
                    return self._perform_request(client, race_id=race_id)
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    last_error = exc
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    last_error = exc
                    # Do not retry non-transient 4xx client errors (except 429 rate limit)
                    if 400 <= status < 500 and status != 429:
                        break

                if attempt < max_attempts:
                    backoff = 0.5 * (2 ** (attempt - 1))
                    logger.warning(
                        "HKJC adapter request failed (attempt %d/%d): %s; retrying in %.1fs",
                        attempt,
                        max_attempts,
                        last_error,
                        backoff,
                    )
                    self._sleep(backoff)
        finally:
            if owns_client:
                client.close()

        raise RuntimeError(f"Live HKJC adapter request failed after {max_attempts} attempt(s): {last_error}")

    def fetch_races(self) -> list[Race]:
        if not self.api_url:
            cached = self._load_cache()
            if cached is not None:
                logger.warning("HKJC_API_URL not set; falling back to local cache %s", self.cache_file)
                return cached
            raise RuntimeError(
                "HKJC_API_URL environment variable is not configured and no local cache is available. "
                "Set HKJC_API_URL (and optional HKJC_API_KEY) or use --provider mock / csv."
            )

        try:
            payload = self._fetch_live_payload()
            races = self.response_parser(payload)
            self._save_cache(races)
            return races
        except Exception as exc:
            cached = self._load_cache()
            if cached is not None:
                logger.warning(
                    "Live fetch failed (%s); falling back to local cache %s",
                    exc,
                    self.cache_file,
                )
                return cached
            raise RuntimeError(f"Live fetch failed and no local cache available: {exc}") from exc
