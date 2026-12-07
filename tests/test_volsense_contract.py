"""Offline contract tests verifying the upgraded VolSense package & checkpoint integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pandas as pd
import pytest
from volsense_inference.forecast_engine import Forecast
from volsense_inference.sector_mapping import get_sector_map, get_ticker_type_map
from volsense_inference.signal_engine import SignalEngine

from alphacouncil.config import AppSettings
from alphacouncil.persistence import DailyCacheManager
from alphacouncil.tools.vol_tools import VolSenseService


def test_volsense_imported_from_installed_package_not_vendored() -> None:
    import volsense_inference

    pkg_path = Path(volsense_inference.__file__).resolve()
    assert "modules/VolSense" not in str(pkg_path)


def test_production_checkpoints_exist_at_settings_path() -> None:
    settings = AppSettings()
    ckpt_dir = settings.resolved_volsense_checkpoints_dir
    assert ckpt_dir.is_dir()
    for required_file in (
        "volnetx.pth",
        "volnetx.meta.json",
        "volnetx_bundle.pkl",
        "volnetx.full.pkl",
    ):
        assert (ckpt_dir / required_file).is_file(), f"Missing checkpoint file: {required_file}"


def test_sector_and_ticker_type_maps_contract() -> None:
    sector_map = get_sector_map("v507")
    type_map = get_ticker_type_map("volnetx")

    assert len(sector_map) > 500
    assert len(type_map) > 500
    for symbol in ("NVDA", "AAPL", "SPY"):
        assert symbol in sector_map
        assert symbol in type_map


def test_forecast_engine_loads_volnetx_checkpoint_offline() -> None:
    settings = AppSettings()
    engine = Forecast(
        model_version=settings.volsense_model_version,
        checkpoints_dir=str(settings.resolved_volsense_checkpoints_dir),
        start=settings.volsense_history_start,
    )
    assert engine.model is not None
    assert engine.meta is not None


def test_volsense_service_hydrate_market_contract_offline(tmp_path: Path) -> None:
    """Verify SignalEngine + VolSenseService.hydrate_market() serialization end-to-end offline."""
    sample_tickers = ["NVDA", "AAPL", "SPY"]
    preds_df = pd.DataFrame(
        {
            "ticker": sample_tickers,
            "pred_vol_1": [0.42, 0.25, 0.14],
            "pred_vol_5": [0.40, 0.24, 0.15],
            "pred_vol_10": [0.39, 0.23, 0.16],
            "realized_vol": [0.44, 0.26, 0.15],
            "momentum_5d": [0.03, 0.01, -0.01],
            "momentum_10d": [0.05, 0.02, 0.00],
            "momentum_20d": [0.12, 0.04, 0.02],
        }
    )
    dates = pd.date_range("2026-10-01", periods=5, freq="B")
    hist_rows: List[dict[str, Any]] = [
        {"date": d, "ticker": t, "realized_vol": 0.30}
        for t in sample_tickers
        for d in dates
    ]
    df_recent = pd.DataFrame(hist_rows)

    # Confirm SignalEngine accepts the prediction frame directly.
    sig = SignalEngine(model_version="volnetx")
    sig.set_data(preds_df)
    sig.compute_signals(enrich_with_sectors=True)
    assert not sig.signals.empty
    for required_col in ("ticker", "horizon", "sector", "position", "action", "vol_zscore"):
        assert required_col in sig.signals.columns

    # Wire fake Forecast engine into VolSenseService and verify daily cache payload.
    fake_engine = SimpleNamespace(run=lambda tickers: preds_df, df_recent=df_recent)
    cache = DailyCacheManager(log_dir=tmp_path)
    service = VolSenseService(cache=cache)
    service.universe_map = {t: get_sector_map("v507")[t] for t in sample_tickers}
    service._forecast_engine = fake_engine  # type: ignore[assignment]

    service.hydrate_market()

    nvda = cache.get_valid_entry("NVDA")
    assert nvda is not None
    assert nvda["ticker"] == "NVDA"
    expected_keys = {"ticker", "type", "sector", "signal", "metrics", "context", "plot_data"}
    assert set(nvda.keys()) >= expected_keys
    assert nvda["metrics"]["forecast_5d"] == pytest.approx(0.40)
    assert len(nvda["plot_data"]["history"]) == 5
