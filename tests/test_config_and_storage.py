"""Unit tests for Milestone 2: centralized config, lazy LLM factory, and isolated storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from alphacouncil.config import AppSettings, get_settings, reset_settings_cache
from alphacouncil.data.live_feed import LiveMarketFeed
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.llm import BudgetedLLM, LLMBudgetExceededError, LLMCallBudget
from alphacouncil.persistence import DailyCacheManager, get_daily_cache, reset_daily_cache
from alphacouncil.schema import SectorIntel


class TestAppSettings:
    """Verify pydantic-settings resolution and env overrides."""

    def test_default_paths_resolve_relative_to_project_root(self) -> None:
        settings = AppSettings()
        assert settings.project_root.is_dir()
        assert settings.resolved_data_dir == settings.project_root / "data"
        assert settings.resolved_logs_dir == settings.project_root / "logs"
        assert (
            settings.resolved_volsense_checkpoints_dir
            == settings.project_root / "modules" / "VolSense" / "models"
        )

    def test_env_prefix_overrides(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("ALPHACOUNCIL_LLM_MODEL", "gemini-2.5-pro")
        monkeypatch.setenv("ALPHACOUNCIL_MAX_LLM_CALLS_PER_RUN", "4")
        monkeypatch.setenv("ALPHACOUNCIL_DATA_DIR", str(tmp_path))
        reset_settings_cache()
        try:
            cfg = get_settings()
            assert cfg.llm_model == "gemini-2.5-pro"
            assert cfg.max_llm_calls_per_run == 4
            assert cfg.resolved_data_dir == tmp_path
            assert cfg.portfolio_path == tmp_path / "paper_portfolio.json"
        finally:
            reset_settings_cache()


class TestLLMCallBudget:
    """Verify per-run LLM invocation budgeting."""

    def test_budgeted_llm_enforces_call_cap(
        self,
        mock_llm_factory: Callable[[Any], Any],
    ) -> None:
        inner = mock_llm_factory({"ok": True})
        budget = LLMCallBudget(max_calls=2)
        wrapped = BudgetedLLM(inner, budget).bind_tools([]).with_structured_output(dict)

        assert wrapped.invoke("call-1") == {"ok": True}
        assert wrapped.invoke("call-2") == {"ok": True}
        assert budget.remaining == 0

        with pytest.raises(LLMBudgetExceededError):
            wrapped.invoke("call-3")


class TestStorageIsolationAndAtomicity:
    """Verify DailyCacheManager, LiveMarketFeed, SentimentCache, and PortfolioService."""

    def test_daily_cache_manager_isolated_to_tmp_path(self, tmp_path: Path) -> None:
        reset_daily_cache()
        cache = get_daily_cache(log_dir=tmp_path)
        assert isinstance(cache, DailyCacheManager)
        assert Path(cache.file_path).parent == tmp_path

        cache.store_entry("nvda", {"signal": "BUY", "z_score": -1.1})
        assert cache.get_valid_entry("NVDA") == {"signal": "BUY", "z_score": -1.1}

        # Reload from disk to verify atomic persistence.
        reloaded = DailyCacheManager(log_dir=tmp_path)
        assert reloaded.get_valid_entry("NVDA") == {"signal": "BUY", "z_score": -1.1}

        cache.clear()
        assert cache.get_valid_entry("NVDA") is None

    def test_live_market_feed_loads_valid_disk_csv_without_network(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "market_cache.csv"
        csv_path.write_text("ticker,price\nNVDA,125.5\nAAPL,210.25\nBAD,-5.0\n", encoding="utf-8")

        feed = LiveMarketFeed(cache_path=csv_path, ttl_hours=24, universe=["NVDA", "AAPL"])
        assert feed.get_price("nvda") == pytest.approx(125.5)
        assert feed.get_price("AAPL") == pytest.approx(210.25)
        assert feed.get_price("BAD") is None
        assert feed.get_price("UNKNOWN") is None

    def test_sentiment_cache_optional_disk_persistence(
        self,
        tmp_path: Path,
        sample_sector_intel: SectorIntel,
    ) -> None:
        cache_file = tmp_path / "sentiment_cache.json"
        cache = SentimentCache(ttl_minutes=60, cache_path=cache_file)
        cache.set("NVDA", sample_sector_intel)
        assert cache_file.exists()

        # Reload into a fresh SentimentCache instance and verify deserialization.
        reloaded = SentimentCache(ttl_minutes=60, cache_path=cache_file)
        assert reloaded.get("nvda") == sample_sector_intel

    def test_portfolio_service_atomic_save_and_reload(
        self,
        tmp_path: Path,
        mock_price_lookup: Callable[[str], float | None],
    ) -> None:
        svc = PortfolioService(
            data_dir=tmp_path,
            filename="ledger.json",
            price_lookup=mock_price_lookup,
        )
        msg = svc.execute_trade("NVDA", "BUY", 25, 120.0)
        assert "FILLED" in msg

        # Verify valid JSON on disk and clean reload.
        raw = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
        assert raw["cash_balance"] == pytest.approx(97000.0)

        reloaded = PortfolioService(
            data_dir=tmp_path,
            filename="ledger.json",
            price_lookup=mock_price_lookup,
        )
        assert reloaded.get_cash() == pytest.approx(97000.0)
        holding = reloaded.get_holding("NVDA")
        assert holding is not None
        assert holding.quantity == 25
