"""Offline unit tests for HKJCLiveAdapter (rate limiting, retry, GraphQL/REST, and cache fallback)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.config import HKJCAdapterConfig
from src.providers.hkjc_adapter import HKJCLiveAdapter

SAMPLE_PAYLOAD = {
    "race_id": "ST_LIVE_R01",
    "race_date": "2026-12-29",
    "venue": "ST",
    "distance_m": 1200,
    "runners": [
        {
            "horse_no": 1,
            "horse_name": "即時示範馬",
            "jockey_trainer": "潘頓/蔡約翰",
            "win_odds": 3.5,
            "open_odds": 4.5,
            "form_score": 85,
            "jt_score": 88,
            "draw": 2,
            "weight_lbs": 126,
        },
        {
            "horse_no": 2,
            "horse_name": "對手示範馬",
            "jockey_trainer": "布文/羅富全",
            "win_odds": 4.8,
            "open_odds": 4.6,
            "form_score": 80,
            "jt_score": 82,
            "draw": 6,
            "weight_lbs": 124,
        },
    ],
}


def test_adapter_retries_and_caches_then_falls_back(tmp_path: Path) -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        assert request.headers.get("Authorization") == "Bearer test-key-from-env"
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": "temporary overload"})
        return httpx.Response(200, json=SAMPLE_PAYLOAD)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = HKJCLiveAdapter(
        api_url="https://example.invalid/api/races",
        api_key="test-key-from-env",
        api_mode="rest",
        config=HKJCAdapterConfig(max_retries=3, min_request_interval_seconds=0.0, cache_dir=str(tmp_path)),
        http_client=client,
        sleep_fn=sleeps.append,
    )

    races = adapter.fetch_races()
    assert len(races) == 1
    assert races[0].race_id == "ST_LIVE_R01"
    assert attempts["count"] == 2
    assert len(sleeps) == 1
    assert (tmp_path / "latest_races.json").exists()

    # Now simulate outage -> adapter should fall back to local cache seamlessly
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": "bad gateway"})

    failing_client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    fallback_adapter = HKJCLiveAdapter(
        api_url="https://example.invalid/api/races",
        api_mode="rest",
        config=HKJCAdapterConfig(max_retries=2, min_request_interval_seconds=0.0, cache_dir=str(tmp_path)),
        http_client=failing_client,
        sleep_fn=lambda _: None,
    )
    cached_races = fallback_adapter.fetch_races()
    assert len(cached_races) == 1
    assert cached_races[0].race_id == "ST_LIVE_R01"


def test_adapter_graphql_mode(tmp_path: Path) -> None:
    def graphql_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(200, json={"data": {"races": [SAMPLE_PAYLOAD]}})

    client = httpx.Client(transport=httpx.MockTransport(graphql_handler))
    adapter = HKJCLiveAdapter(
        api_url="https://example.invalid/graphql",
        api_mode="graphql",
        config=HKJCAdapterConfig(max_retries=1, min_request_interval_seconds=0.0, cache_dir=str(tmp_path)),
        http_client=client,
        sleep_fn=lambda _: None,
    )
    races = adapter.fetch_races()
    assert races[0].race_id == "ST_LIVE_R01"


def test_adapter_raises_when_unconfigured_and_no_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HKJC_API_URL", raising=False)
    monkeypatch.delenv("HKJC_API_KEY", raising=False)

    adapter = HKJCLiveAdapter(
        config=HKJCAdapterConfig(cache_dir=str(tmp_path / "empty_cache")),
    )
    with pytest.raises(RuntimeError, match="HKJC_API_URL"):
        adapter.fetch_races()
