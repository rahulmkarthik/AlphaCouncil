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


def test_volsense_earnings_heat_handles_mismatched_datetime_resolutions() -> None:
    import pandas as pd
    from volsense_core.data.feature_engineering import add_earnings_heat

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-01", "2026-11-02"]).astype("datetime64[ms]"),
            "ticker": ["NVDA", "NVDA"],
            "realized_vol": [0.35, 0.36],
        }
    )
    earnings_df = pd.DataFrame(
        {
            "ticker": ["NVDA"],
            "date": pd.to_datetime(["2026-11-10"]).astype("datetime64[us]"),
        }
    )

    out = add_earnings_heat(df, earnings_df)
    assert "event_earnings_heat" in out.columns
    assert (out["event_earnings_heat"] > 0).all()


def test_volsense_build_dataset_drops_weekend_nans_before_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import pandas as pd
    from volsense_core.data import fetch as vol_fetch

    # Simulate 40 calendar days where equities have NaN on Sat/Sun (days 5, 6, 12, 13, ...).
    dates = pd.date_range("2026-10-01", periods=40, freq="D")
    closes = [100.0 + i if d.weekday() < 5 else np.nan for i, d in enumerate(dates)]
    fake_df = pd.DataFrame({"date": dates, "close": closes})

    monkeypatch.setattr(vol_fetch, "fetch_ohlcv", lambda **kwargs: {"NVDA": fake_df})

    dataset = vol_fetch.build_dataset(tickers=["NVDA"], window=5, show_progress=False)
    assert not dataset.empty
    assert set(dataset["ticker"]) == {"NVDA"}
    assert dataset["realized_vol"].notna().all()
