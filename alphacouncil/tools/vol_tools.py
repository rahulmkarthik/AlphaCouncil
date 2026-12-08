"""VolSense volatility forecasting service and LangChain tool wrappers."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
from pydantic import BaseModel, Field
from volsense_inference.forecast_engine import Forecast
from volsense_inference.sector_mapping import get_sector_map, get_ticker_type_map
from volsense_inference.signal_engine import SignalEngine

from alphacouncil.config import get_settings
from alphacouncil.persistence import (
    DailyCacheManager,
    compute_checkpoint_fingerprint,
    get_daily_cache,
)
from alphacouncil.utils.langchain_stub import tool

logger = logging.getLogger(__name__)


def _load_checkpoint_tickers(checkpoints_dir: Path, model_version: str) -> Optional[set[str]]:
    """Read active ticker_to_id keys from `<model_version>.meta.json` if present."""
    meta_path = checkpoints_dir / f"{model_version}.meta.json"
    if not meta_path.is_file():
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        ticker_to_id = meta.get("ticker_to_id")
        if isinstance(ticker_to_id, dict) and ticker_to_id:
            return {str(t).upper() for t in ticker_to_id.keys()}
    except Exception as exc:
        logger.warning("Failed to read ticker_to_id from %s: %s", meta_path, exc)
    return None


class VolSenseService:
    """Lazy wrapper around VolSense batch inference and daily JSON caching."""

    _instance: Optional["VolSenseService"] = None
    _forecast_engine: Optional[Forecast] = None

    @classmethod
    def get_instance(cls) -> "VolSenseService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(
        self,
        model_version: Optional[str] = None,
        universe_version: Optional[str] = None,
        checkpoints_dir: Optional[Union[Path, str]] = None,
        cache: Optional[DailyCacheManager] = None,
        lookback_days: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.model_version = model_version or settings.volsense_model_version
        self.universe_version = universe_version or settings.volsense_universe_version
        self.history_start = settings.volsense_history_start
        self.lookback_days = (
            lookback_days if lookback_days is not None else settings.volsense_lookback_days
        )
        ckpt_path = (
            Path(checkpoints_dir)
            if checkpoints_dir is not None
            else settings.resolved_volsense_checkpoints_dir
        )
        self.checkpoints_dir = str(ckpt_path)
        self.checkpoint_fingerprint = compute_checkpoint_fingerprint(
            ckpt_path / f"{self.model_version}.pth"
        )

        sector_map = get_sector_map(self.universe_version)
        active_tickers = _load_checkpoint_tickers(ckpt_path, self.model_version)
        if active_tickers is not None:
            self.universe_map = {
                ticker: sector_map.get(ticker, "Unknown") for ticker in sorted(active_tickers)
            }
        else:
            self.universe_map = sector_map
        self._cache = cache
        self._uses_custom_cache_key = (
            checkpoints_dir is not None or model_version is not None
        )

    def _get_cache(self) -> DailyCacheManager:
        if self._cache is not None:
            return self._cache
        if self._uses_custom_cache_key:
            self._cache = get_daily_cache(
                model_version=self.model_version,
                checkpoint_fingerprint=self.checkpoint_fingerprint,
            )
            return self._cache
        return get_daily_cache()

    def _ensure_loaded(self) -> None:
        if self._forecast_engine is None:
            logger.info(
                "Loading VolSense model '%s' (fp=%s, lookback=%dd) from %s",
                self.model_version,
                self.checkpoint_fingerprint,
                self.lookback_days,
                self.checkpoints_dir,
            )
            self._forecast_engine = Forecast(
                model_version=self.model_version,
                checkpoints_dir=self.checkpoints_dir,
                start=self.history_start,
                lookback_days=self.lookback_days,
            )

    def hydrate_market(self) -> None:
        """Run batch inference across the configured universe and persist to today's daily cache."""
        self._ensure_loaded()
        assert self._forecast_engine is not None
        cache = self._get_cache()
        cache._check_date_change()
        tickers = list(self.universe_map.keys())

        logger.info(
            "Hydrating market: batch inference on %d tickers (%s)...",
            len(tickers),
            self.model_version,
        )
        preds = self._forecast_engine.run(tickers=tickers)

        sig = SignalEngine(model_version=self.model_version)
        sig.set_data(preds)
        sig.compute_signals(enrich_with_sectors=True)

        type_map = get_ticker_type_map(self.model_version)
        full_hist = self._forecast_engine.df_recent

        count = 0
        for ticker in tickers:
            row_slice = sig.signals[sig.signals["ticker"] == ticker]
            if row_slice.empty:
                continue

            z_scores_by_horizon: Dict[int, float] = {}
            for h in (1, 5, 10):
                h_row = row_slice[row_slice["horizon"] == h]
                z_scores_by_horizon[h] = (
                    round(float(h_row.iloc[0].get("vol_zscore", 0)), 2) if not h_row.empty else 0.0
                )

            h5_rows = row_slice[row_slice["horizon"] == 5]
            row = h5_rows.iloc[0] if not h5_rows.empty else row_slice.iloc[0]

            h1_rows = row_slice[row_slice["horizon"] == 1]
            row_h1 = h1_rows.iloc[0] if not h1_rows.empty else row

            t_hist = full_hist[full_hist["ticker"] == ticker].sort_values("date").tail(180)
            history_json = [
                {
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "realized_vol": (
                        float(r["realized_vol"]) if pd.notna(r["realized_vol"]) else None
                    ),
                }
                for _, r in t_hist.iterrows()
            ]

            forecast_levels: Dict[str, Optional[float]] = {}
            for h in (1, 5, 10):
                col = f"pred_vol_{h}"
                if col in preds.columns:
                    val = preds.loc[preds["ticker"] == ticker, col].values[0]
                    forecast_levels[str(h)] = float(val) if pd.notna(val) else None

            pred_1d_fallback = (
                preds.loc[preds["ticker"] == ticker, "pred_vol_1"].values[0]
                if "pred_vol_1" in preds.columns
                else 0
            )
            pred_10d_fallback = (
                preds.loc[preds["ticker"] == ticker, "pred_vol_10"].values[0]
                if "pred_vol_10" in preds.columns
                else 0
            )

            payload: Dict[str, Any] = {
                "ticker": ticker,
                "type": type_map.get(ticker, "Equity"),
                "sector": str(row.get("sector", "Unknown")),
                "signal": {
                    "position": str(row.get("position", "NEUTRAL")),
                    "action": str(row.get("action", "Wait")),
                    "strength": float(row.get("signal_strength", 0.0)),
                },
                "metrics": {
                    "current_vol": round(float(row_h1.get("today_vol", 0)), 4),
                    "forecast_1d": round(float(row.get("forecast_vol_1", pred_1d_fallback)), 4),
                    "forecast_5d": round(float(row.get("forecast_vol", 0)), 4),
                    "forecast_10d": round(float(row.get("forecast_vol_10", pred_10d_fallback)), 4),
                    "vol_spread_pct": round(float(row_h1.get("vol_spread", 0)), 4),
                    "z_score": z_scores_by_horizon.get(5, 0.0),
                    "z_score_1d": z_scores_by_horizon.get(1, 0.0),
                    "z_score_5d": z_scores_by_horizon.get(5, 0.0),
                    "z_score_10d": z_scores_by_horizon.get(10, 0.0),
                    "term_spread_10v5": round(float(row.get("term_spread_10v5", 0)), 4),
                    "momentum_5d": round(float(row.get("momentum_5d", 0)), 4),
                    "momentum_20d": round(float(row.get("momentum_20d", 0)), 4),
                },
                "context": {
                    "regime": str(row.get("regime_flag", "Normal")),
                    "sector_z_score": round(float(row.get("sector_z", 0)), 2),
                    "rank_in_sector": round(float(row.get("rank_sector", 0.5)), 2),
                    "heuristic_signal": str(row.get("position", "neutral")),
                },
                "plot_data": {
                    "history": history_json,
                    "forecasts": forecast_levels,
                },
            }

            cache._cache[ticker] = payload
            count += 1

        cache._save_cache()
        logger.info("Market hydration complete: logged %d tickers.", count)

    def get_rich_data(self, ticker: str) -> Dict[str, Any]:
        symbol = ticker.upper()
        if symbol not in self.universe_map:
            return {
                "error": (
                    f"Ticker {symbol} is not in the active {self.model_version} universe "
                    f"({len(self.universe_map)} tickers)."
                )
            }

        cache = self._get_cache()
        cached_result = cache.get_valid_entry(symbol)
        if cached_result:
            return cached_result

        logger.info("Cache miss for %s; triggering market hydration.", symbol)
        self.hydrate_market()
        cached_result = cache.get_valid_entry(symbol)
        if cached_result:
            return cached_result

        return {
            "error": (
                f"Ticker {symbol} hydration produced no valid forecast "
                f"for {self.model_version}."
            )
        }


def _fetch_vol_payload(ticker: str) -> str:
    service = VolSenseService.get_instance()
    try:
        data = service.get_rich_data(ticker.upper())
        return json.dumps(data)
    except Exception as exc:  # pragma: no cover - defensive path
        return json.dumps({"error": str(exc)})


class TickerInput(BaseModel):
    ticker: str = Field(description="The stock ticker symbol (e.g. 'NVDA')")


@tool("get_vol_metrics", args_schema=TickerInput)
def get_vol_metrics(ticker: str) -> str:
    """Returns rich volatility metrics including spreads, sector ranks, and heuristics."""
    return _fetch_vol_payload(ticker)


@tool("get_volatility_forecast", args_schema=TickerInput)
def get_volatility_forecast(ticker: str) -> str:
    """Compatibility wrapper mirroring the original forecast tool name."""
    return _fetch_vol_payload(ticker)


@tool("get_sector_trends")
def get_sector_trends() -> str:
    """Summarize cached sector signals from the latest hydration run."""
    cache = get_daily_cache()
    if not getattr(cache, "_cache", {}):
        try:
            VolSenseService.get_instance().hydrate_market()
        except Exception as exc:  # pragma: no cover - defensive path
            return json.dumps({"error": str(exc)})

    if not cache._cache:
        return json.dumps({"error": "No volatility cache available for today."})

    sector_stats: dict[str, list[float]] = defaultdict(list)
    signal_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for payload in cache._cache.values():
        sector = payload.get("sector", "Unknown")
        signal_block = payload.get("signal", {}) or {}
        strength = signal_block.get("strength")
        position = (signal_block.get("position") or "NEUTRAL").upper()

        if strength is not None:
            try:
                sector_stats[sector].append(float(strength))
            except (TypeError, ValueError):
                pass

        signal_counts[sector][position] += 1

    summary = []
    for sector, strengths in sector_stats.items():
        avg_strength = sum(strengths) / len(strengths) if strengths else 0.0
        counts = dict(signal_counts.get(sector, {}))
        summary.append(
            {
                "sector": sector,
                "avg_signal_strength": round(avg_strength, 4),
                "positions": counts,
                "observation_count": sum(counts.values()),
            }
        )

    summary.sort(key=lambda item: item["avg_signal_strength"], reverse=True)
    return json.dumps({"sectors": summary})
