"""Offline unit tests for VolSense and Tavily tool wrappers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from alphacouncil.persistence import DailyCacheManager
from alphacouncil.tools.search_tools import market_news_search, search_tavily
from alphacouncil.tools.vol_tools import VolSenseService, get_sector_trends


def test_volsense_service_serves_cached_entry_offline(
    tmp_path: Path,
    sample_vol_payload: Dict[str, Any],
) -> None:
    cache = DailyCacheManager(log_dir=tmp_path)
    cache.store_entry("NVDA", sample_vol_payload)

    service = VolSenseService(cache=cache)
    result = service.get_rich_data("nvda")
    assert result == sample_vol_payload

    missing = service.get_rich_data("NOT_A_REAL_TICKER_XYZ")
    assert "error" in missing


def test_get_sector_trends_aggregates_cached_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = DailyCacheManager(log_dir=tmp_path)
    cache.store_entry(
        "NVDA",
        {"sector": "Technology", "signal": {"position": "BUY_DIP", "strength": 0.9}},
    )
    cache.store_entry(
        "MSFT",
        {"sector": "Technology", "signal": {"position": "BUY_DIP", "strength": 0.7}},
    )
    cache.store_entry(
        "JPM",
        {"sector": "Financials", "signal": {"position": "NEUTRAL", "strength": 0.2}},
    )

    monkeypatch.setattr("alphacouncil.tools.vol_tools.get_daily_cache", lambda: cache)
    parsed = json.loads(get_sector_trends.invoke({}))
    sectors = parsed["sectors"]

    assert len(sectors) == 2
    assert sectors[0]["sector"] == "Technology"
    assert sectors[0]["avg_signal_strength"] == pytest.approx(0.8)
    assert sectors[0]["positions"] == {"BUY_DIP": 2}
    assert sectors[1]["sector"] == "Financials"


def test_search_tavily_handles_offline_failure_gracefully() -> None:
    # Offline guard blocks TavilyClient.search; wrapper must catch and return [].
    assert search_tavily("NVDA earnings", max_results=3) == []
    assert market_news_search.invoke({"query": "NVDA earnings"}) == "No news results available."
