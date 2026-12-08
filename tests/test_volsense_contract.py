"""Offline contract tests for VolNetX v2.1 runtime, metadata, forecasts, and cache keys."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pandas as pd
import pytest
from volsense_inference.forecast_engine import Forecast
from volsense_inference.model_loader import load_model
from volsense_inference.predictor import predict_batch, predict_single
from volsense_inference.sector_mapping import get_sector_map, get_ticker_type_map
from volsense_inference.signal_engine import SignalEngine

from alphacouncil.config import AppSettings, get_settings, reset_settings_cache
from alphacouncil.persistence import DailyCacheManager, compute_checkpoint_fingerprint
from alphacouncil.tools.vol_tools import VolSenseService
from alphacouncil.universe import get_active_universe


def test_volsense_imported_from_installed_package_not_vendored() -> None:
    import volsense_inference

    pkg_path = Path(volsense_inference.__file__).resolve()
    assert "modules/VolSense" not in str(pkg_path)


def test_volnetx_v2_1_portable_artifacts_and_retired_pickles() -> None:
    settings = AppSettings()
    ckpt_dir = settings.resolved_volsense_checkpoints_dir
    assert ckpt_dir.is_dir()

    # Portable v2.1 artifacts must exist.
    assert (ckpt_dir / "volnetx.pth").is_file()
    assert (ckpt_dir / "volnetx.meta.json").is_file()

    # Legacy pickle bundles must be retired.
    assert not (ckpt_dir / "volnetx.full.pkl").exists()
    assert not (ckpt_dir / "volnetx_bundle.pkl").exists()


def test_volnetx_v2_1_metadata_and_strict_loader_contract() -> None:
    settings = AppSettings()
    model, meta, scalers, ticker_to_id, features = load_model(
        "volnetx",
        checkpoints_dir=settings.resolved_volsense_checkpoints_dir,
        strict=True,
    )
    assert model is not None
    assert meta["config"]["target_mode"] == "residual_log"
    assert meta["vol_window"] == 15
    assert len(features) == 22
    assert "event_earnings_heat" not in features
    assert len(ticker_to_id) == 490
    assert "GEHC" not in ticker_to_id
    assert "ZZZZ" not in ticker_to_id
    for symbol in ("AAPL", "SPY", "TLT"):
        assert symbol in ticker_to_id


def test_forecast_engine_v2_1_defaults_and_offline_load() -> None:
    settings = AppSettings()
    engine = Forecast(
        model_version=settings.volsense_model_version,
        checkpoints_dir=str(settings.resolved_volsense_checkpoints_dir),
        start=settings.volsense_history_start,
        lookback_days=settings.volsense_lookback_days,
    )
    assert engine.model is not None
    assert engine.meta["config"]["target_mode"] == "residual_log"
    assert engine.lookback_days == 240
    assert len(engine.features) == 22
    assert "event_earnings_heat" not in engine.features


def test_volnetx_v2_1_calibrated_forecasts_and_unknown_ticker_handling(tmp_path: Path) -> None:
    """Verify residual_log reconstruction produces positive finite vols & rejects unknowns."""
    settings = AppSettings()
    model, meta, scalers, ticker_to_id, features = load_model(
        "volnetx",
        checkpoints_dir=settings.resolved_volsense_checkpoints_dir,
        strict=True,
    )
    window = int(meta.get("window", 65))
    sample_tickers = ["AAPL", "SPY", "TLT"]
    dates = pd.date_range("2026-06-01", periods=window + 5, freq="B")

    rows: List[dict[str, Any]] = []
    for ticker, base_vol in (("AAPL", 0.24), ("SPY", 0.15), ("TLT", 0.16)):
        scaler = scalers.get(ticker) if isinstance(scalers, dict) else None
        raw_means = getattr(scaler, "mean_", None)
        means = np.asarray(raw_means, dtype=float).reshape(-1) if raw_means is not None else None
        for idx, dt in enumerate(dates):
            row: dict[str, Any] = {
                "date": dt,
                "ticker": ticker,
                "realized_vol": base_vol + 0.002 * math.sin(idx),
            }
            for feat_idx, feat in enumerate(features):
                if feat not in row:
                    baseline = float(means[feat_idx]) if means is not None else 0.0
                    row[feat] = baseline
            rows.append(row)
    df_recent = pd.DataFrame(rows)

    # Batch prediction on valid tickers + unknown tickers skips unknowns cleanly.
    preds = predict_batch(
        model,
        meta,
        df_recent,
        sample_tickers + ["GEHC", "ZZZZ"],
        scalers=scalers,
        ticker_to_id=ticker_to_id,
        features=features,
    )
    assert set(preds["ticker"]) == set(sample_tickers)
    for col in ("pred_vol_1", "pred_vol_5", "pred_vol_10"):
        assert col in preds.columns
        vals = preds[col].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals))
        # Calibrated annualized volatility levels (not raw log-deltas near 0).
        assert np.all(vals > 0.01)
        assert np.all(vals < 3.0)

    # Strict unknown-ticker handling: predict_single raises KeyError.
    with pytest.raises(KeyError):
        predict_single(
            model,
            meta,
            df_recent,
            "GEHC",
            scalers=scalers,
            ticker_to_id=ticker_to_id,
            features=features,
        )

    # VolSenseService handles out-of-universe tickers gracefully without hydrating or crashing.
    cache = DailyCacheManager(log_dir=tmp_path)
    service = VolSenseService(cache=cache)
    assert len(service.universe_map) == 490
    for bad_ticker in ("GEHC", "ZZZZ"):
        err = service.get_rich_data(bad_ticker)
        assert "error" in err
        assert bad_ticker in err["error"]


def test_daily_cache_includes_8char_checkpoint_fingerprint(tmp_path: Path) -> None:
    settings = AppSettings()
    expected_fp = compute_checkpoint_fingerprint(
        settings.resolved_volsense_checkpoints_dir / "volnetx.pth"
    )
    assert re.fullmatch(r"[0-9a-f]{8}", expected_fp)

    cache_a = DailyCacheManager(log_dir=tmp_path)
    assert cache_a.checkpoint_fingerprint == expected_fp
    assert f"vol_cache_volnetx_{expected_fp}_" in cache_a.filename

    # Changing checkpoint fingerprint automatically isolates into a new cache file.
    cache_b = DailyCacheManager(log_dir=tmp_path, checkpoint_fingerprint="deadbeef")
    cache_a.store_entry("AAPL", {"signal": "BUY"})
    assert cache_b.get_valid_entry("AAPL") is None


def test_volsense_models_dir_env_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Programmatic keyword override works via populate_by_name=True.
    direct = AppSettings(volsense_checkpoints_dir=tmp_path)
    assert direct.resolved_volsense_checkpoints_dir == tmp_path

    monkeypatch.setenv("VOLSENSE_MODELS_DIR", str(tmp_path))
    reset_settings_cache()
    try:
        assert get_settings().resolved_volsense_checkpoints_dir == tmp_path
    finally:
        reset_settings_cache()


def test_volsense_service_custom_checkpoint_isolates_and_memoizes_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Custom checkpoints_dir must produce its own fingerprinted, memoized DailyCacheManager."""
    ckpt_dir = tmp_path / "custom_models"
    ckpt_dir.mkdir()
    custom_ckpt = ckpt_dir / "volnetx.pth"
    custom_ckpt.write_bytes(b"custom-volnetx-weights-v2.1-test")
    expected_fp = compute_checkpoint_fingerprint(custom_ckpt)

    logs_dir = tmp_path / "logs"
    monkeypatch.setenv("ALPHACOUNCIL_LOGS_DIR", str(logs_dir))
    reset_settings_cache()
    try:
        service = VolSenseService(checkpoints_dir=ckpt_dir)
        cache_first = service._get_cache()
        cache_second = service._get_cache()

        assert cache_first is cache_second
        assert cache_first.checkpoint_fingerprint == expected_fp
        assert f"vol_cache_volnetx_{expected_fp}_" in cache_first.filename
        assert Path(cache_first.file_path).parent == logs_dir
    finally:
        reset_settings_cache()


def test_active_universe_matches_490_volnetx_tickers() -> None:
    active = get_active_universe()
    assert len(active) == 490
    assert "AAPL" in active
    assert "SPY" in active
    assert "TLT" in active
    assert "GEHC" not in active


def test_sector_and_ticker_type_maps_contract() -> None:
    sector_map = get_sector_map("v507")
    type_map = get_ticker_type_map("volnetx")

    assert len(sector_map) > 480
    assert len(type_map) > 480
    for symbol in ("NVDA", "AAPL", "SPY"):
        assert symbol in sector_map
        assert symbol in type_map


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

    sig = SignalEngine(model_version="volnetx")
    sig.set_data(preds_df)
    sig.compute_signals(enrich_with_sectors=True)
    assert not sig.signals.empty
    for required_col in ("ticker", "horizon", "sector", "position", "action", "vol_zscore"):
        assert required_col in sig.signals.columns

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
