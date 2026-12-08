"""Daily volatility cache manager with checkpoint fingerprinting and atomic disk writes."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional, Union

from alphacouncil.config import get_settings

logger = logging.getLogger(__name__)


def compute_checkpoint_fingerprint(checkpoint_path: Optional[Union[Path, str]]) -> str:
    """Return an 8-char SHA-256 fingerprint of a model checkpoint, or 'default' if absent."""
    if checkpoint_path is None:
        return "default"
    path = Path(checkpoint_path)
    if not path.is_file():
        return "default"
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:8]


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically using a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class DailyCacheManager:
    """Stores one volatility snapshot JSON per calendar day + model checkpoint fingerprint."""

    def __init__(
        self,
        log_dir: Optional[Union[Path, str]] = None,
        *,
        model_version: Optional[str] = None,
        checkpoint_fingerprint: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.log_dir = Path(log_dir) if log_dir is not None else settings.resolved_logs_dir
        self.model_version = model_version or settings.volsense_model_version
        if checkpoint_fingerprint is not None:
            self.checkpoint_fingerprint = checkpoint_fingerprint
        else:
            ckpt_file = settings.resolved_volsense_checkpoints_dir / f"{self.model_version}.pth"
            self.checkpoint_fingerprint = compute_checkpoint_fingerprint(ckpt_file)

        self._init_date = date.today().isoformat()
        self.filename = self._build_filename(self._init_date)
        self.file_path = str(self.log_dir / self.filename)

        self._ensure_file_exists()
        self._cache = self._load_cache()

    def _build_filename(self, iso_date: str) -> str:
        return f"vol_cache_{self.model_version}_{self.checkpoint_fingerprint}_{iso_date}.json"

    def _check_date_change(self) -> bool:
        """Refresh file pointer if the calendar date rolled over."""
        current_date = date.today().isoformat()
        if current_date != self._init_date:
            logger.info(
                "Date changed from %s to %s; rolling daily cache",
                self._init_date,
                current_date,
            )
            self._init_date = current_date
            self.filename = self._build_filename(self._init_date)
            self.file_path = str(self.log_dir / self.filename)
            self._ensure_file_exists()
            self._cache = self._load_cache()
            return True
        return False

    def is_stale(self) -> bool:
        """Check if cache is from a previous calendar day."""
        return date.today().isoformat() != self._init_date

    def get_cache_date(self) -> str:
        """Return the ISO date string of the active cache file."""
        return self._init_date

    def _ensure_file_exists(self) -> None:
        path = Path(self.file_path)
        if not path.exists():
            try:
                _atomic_write_json(path, {})
            except Exception as exc:
                logger.error("Could not create daily cache file %s: %s", path, exc)

    def _load_cache(self) -> Dict[str, Any]:
        try:
            with open(self.file_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            _atomic_write_json(Path(self.file_path), self._cache)
        except Exception as exc:
            logger.error("Failed to write daily cache %s: %s", self.file_path, exc)

    def get_valid_entry(self, ticker: str) -> Optional[Dict[str, Any]]:
        self._check_date_change()
        return self._cache.get(ticker.upper())

    def store_entry(self, ticker: str, data: Dict[str, Any]) -> None:
        self._check_date_change()
        self._cache[ticker.upper()] = data
        self._save_cache()

    def clear(self) -> None:
        """Clear the in-memory and on-disk daily cache."""
        self._cache = {}
        self._save_cache()

    def _today_str(self) -> str:
        return self._init_date


_daily_cache: Optional[DailyCacheManager] = None


def get_daily_cache(
    log_dir: Optional[Union[Path, str]] = None,
    *,
    model_version: Optional[str] = None,
    checkpoint_fingerprint: Optional[str] = None,
) -> DailyCacheManager:
    """Return a lazily initialized DailyCacheManager (or a dedicated one if overrides are given)."""
    global _daily_cache
    if log_dir is not None or model_version is not None or checkpoint_fingerprint is not None:
        return DailyCacheManager(
            log_dir=log_dir,
            model_version=model_version,
            checkpoint_fingerprint=checkpoint_fingerprint,
        )
    if _daily_cache is None:
        _daily_cache = DailyCacheManager()
    return _daily_cache


def reset_daily_cache() -> None:
    """Reset the lazily initialized process-wide DailyCacheManager."""
    global _daily_cache
    _daily_cache = None
