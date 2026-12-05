"""Live market price feed with configurable disk caching and atomic writes."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import yfinance as yf
from volsense_inference.sector_mapping import get_sector_map

from alphacouncil.config import get_settings

logger = logging.getLogger(__name__)


class LiveMarketFeed:
    """Fetches and caches recent closing prices for the VolSense universe."""

    _instance: Optional["LiveMarketFeed"] = None

    def __init__(
        self,
        cache_path: Optional[Union[Path, str]] = None,
        ttl_hours: Optional[int] = None,
        universe: Optional[List[str]] = None,
    ) -> None:
        settings = get_settings()
        self.cache_path = (
            Path(cache_path) if cache_path is not None else settings.market_cache_path
        )
        self._ttl = timedelta(
            hours=ttl_hours if ttl_hours is not None else settings.market_cache_ttl_hours
        )
        self.universe = (
            list(universe)
            if universe is not None
            else list(get_sector_map(settings.volsense_universe_version).keys())
        )
        self._price_cache: Dict[str, float] = {}
        self._last_update: Optional[datetime] = None
        self._load_from_disk()

    @classmethod
    def get_instance(cls) -> "LiveMarketFeed":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def _load_from_disk(self) -> None:
        """Load cached prices from CSV if present and fresher than TTL."""
        if not self.cache_path.exists():
            return
        try:
            mtime = self.cache_path.stat().st_mtime
            file_age = datetime.now() - datetime.fromtimestamp(mtime)
            if file_age >= self._ttl:
                logger.info("Market cache at %s expired; refresh required.", self.cache_path)
                return

            df = pd.read_csv(self.cache_path)
            if "ticker" in df.columns and "price" in df.columns:
                for _, row in df.iterrows():
                    ticker = str(row["ticker"]).upper()
                    price = row["price"]
                    if pd.notna(price) and float(price) > 0:
                        self._price_cache[ticker] = float(price)

            self._last_update = datetime.fromtimestamp(mtime)
            logger.info(
                "Loaded %d prices from disk cache %s.",
                len(self._price_cache),
                self.cache_path,
            )
        except Exception as exc:
            logger.warning("Failed to load market cache %s: %s", self.cache_path, exc)

    def _save_to_disk(self) -> None:
        cache_data = [
            {"ticker": t, "price": p}
            for t, p in self._price_cache.items()
            if p is not None and not math.isnan(p) and p > 0
        ]
        cache_df = pd.DataFrame(cache_data, columns=["ticker", "price"])
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.cache_path.parent), suffix=".tmp")
        try:
            os.close(fd)
            cache_df.to_csv(tmp_name, index=False)
            os.replace(tmp_name, self.cache_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def refresh_snapshot(self) -> None:
        """Download latest market prices via yfinance and persist atomically."""
        logger.info("Hydrating market data for %d tickers...", len(self.universe))
        df = yf.download(
            self.universe,
            period="5d",
            auto_adjust=False,
            threads=True,
            progress=False,
        )

        valid_count = 0
        if isinstance(df.columns, pd.MultiIndex):
            available_tickers = df.columns.get_level_values(1).unique().tolist()
            for ticker in self.universe:
                try:
                    if ticker not in available_tickers:
                        continue
                    if ("Close", ticker) in df.columns:
                        series = df[("Close", ticker)].dropna()
                    elif ("Adj Close", ticker) in df.columns:
                        series = df[("Adj Close", ticker)].dropna()
                    else:
                        continue
                    if not series.empty:
                        price = float(series.iloc[-1])
                        if not math.isnan(price) and price > 0:
                            self._price_cache[ticker.upper()] = price
                            valid_count += 1
                except (KeyError, IndexError):
                    continue
        elif "Close" in df.columns and self.universe:
            series = df["Close"].dropna()
            if not series.empty:
                price = float(series.iloc[-1])
                if not math.isnan(price) and price > 0:
                    self._price_cache[self.universe[0].upper()] = price
                    valid_count = 1

        self._save_to_disk()
        self._last_update = datetime.now()
        logger.info(
            "Market data hydrated (%d cached, %d refreshed).",
            len(self._price_cache),
            valid_count,
        )

    def get_price(self, ticker: str) -> Optional[float]:
        symbol = ticker.upper()
        if not self._price_cache:
            try:
                self.refresh_snapshot()
            except Exception as exc:
                logger.warning("Market refresh failed for %s: %s", symbol, exc)
                return None

        price = self._price_cache.get(symbol)
        if price is None or (isinstance(price, float) and (math.isnan(price) or price <= 0)):
            return None
        return price
