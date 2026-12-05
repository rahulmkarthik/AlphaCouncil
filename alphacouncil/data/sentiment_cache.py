"""TTL-based cache for Fundamentalist sentiment analysis with optional disk persistence."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Union

from alphacouncil.config import get_settings
from alphacouncil.schema import SectorIntel

logger = logging.getLogger(__name__)


class SentimentCache:
    """TTL-based cache mapping uppercase ticker/sector keys to SectorIntel records."""

    _instance: Optional["SentimentCache"] = None

    def __init__(
        self,
        ttl_minutes: Optional[int] = None,
        cache_path: Optional[Union[Path, str]] = None,
    ) -> None:
        settings = get_settings()
        resolved_ttl = (
            ttl_minutes if ttl_minutes is not None else settings.sentiment_cache_ttl_minutes
        )
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._ttl = timedelta(minutes=resolved_ttl)
        self._cache_path: Optional[Path] = (
            Path(cache_path) if cache_path is not None else settings.sentiment_cache_path
        )
        if self._cache_path is not None:
            self._load_from_disk()

    @classmethod
    def get_instance(cls) -> "SentimentCache":
        """Singleton accessor."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset process-wide singleton (primarily for tests)."""
        cls._instance = None

    def _load_from_disk(self) -> None:
        if self._cache_path is None or not self._cache_path.exists():
            return
        try:
            with open(self._cache_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            now = datetime.now()
            for key, entry in raw.items():
                expires_at = datetime.fromisoformat(entry["expires_at"])
                if expires_at > now:
                    self._cache[key.upper()] = {
                        "intel": SectorIntel.model_validate(entry["intel"]),
                        "cached_at": datetime.fromisoformat(entry["cached_at"]),
                        "expires_at": expires_at,
                    }
        except Exception as exc:
            logger.warning("Failed to load sentiment cache %s: %s", self._cache_path, exc)

    def _save_to_disk(self) -> None:
        if self._cache_path is None:
            return
        serialized = {
            key: {
                "intel": entry["intel"].model_dump(mode="json"),
                "cached_at": entry["cached_at"].isoformat(),
                "expires_at": entry["expires_at"].isoformat(),
            }
            for key, entry in self._cache.items()
        }
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self._cache_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(serialized, handle, indent=2)
            os.replace(tmp_name, self._cache_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get(self, ticker: str) -> Optional[SectorIntel]:
        """Return cached SectorIntel if present and unexpired, else None."""
        key = ticker.upper()
        entry = self._cache.get(key)
        if entry is None:
            return None

        if datetime.now() > entry["expires_at"]:
            del self._cache[key]
            self._save_to_disk()
            return None

        return entry["intel"]

    def set(self, ticker: str, intel: SectorIntel) -> None:
        """Store sentiment result with TTL."""
        key = ticker.upper()
        now = datetime.now()
        self._cache[key] = {
            "intel": intel,
            "cached_at": now,
            "expires_at": now + self._ttl,
        }
        self._save_to_disk()

    def clear(self, ticker: Optional[str] = None) -> None:
        """Clear cache for a single key or all keys."""
        if ticker:
            self._cache.pop(ticker.upper(), None)
        else:
            self._cache.clear()
        self._save_to_disk()

    def get_cache_info(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get cache metadata for debugging/observability."""
        key = ticker.upper()
        entry = self._cache.get(key)
        if entry:
            return {
                "cached_at": entry["cached_at"].isoformat(),
                "expires_at": entry["expires_at"].isoformat(),
                "ttl_remaining": (entry["expires_at"] - datetime.now()).total_seconds(),
            }
        return None


def get_cached_sentiment(ticker: str) -> Optional[SectorIntel]:
    """Get cached sentiment for a ticker."""
    return SentimentCache.get_instance().get(ticker)


def cache_sentiment(ticker: str, intel: SectorIntel) -> None:
    """Cache sentiment for a ticker."""
    SentimentCache.get_instance().set(ticker, intel)


def clear_sentiment_cache(ticker: Optional[str] = None) -> None:
    """Clear sentiment cache."""
    SentimentCache.get_instance().clear(ticker)
