"""Offline smoke tests verifying packaging, schemas, risk rules, and portfolio math."""

from __future__ import annotations

import math
import os
import socket
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx
import pytest
import requests
import yfinance as yf
from pydantic import ValidationError
from volsense_inference.sector_mapping import get_sector_map

from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.limits import compute_position_headroom
from alphacouncil.execution.portfolio import PortfolioService, PortfolioState
from alphacouncil.execution.risk_rules import DEFAULT_LIMITS
from alphacouncil.schema import (
    NewsStory,
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
)
from alphacouncil.universe import V507_UNIVERSE
from alphacouncil.utils.langchain_stub import tool


class TestOfflineGuard:
    """Ensure the autouse conftest guard blocks all live network/API calls."""

    def test_blocks_raw_socket(self) -> None:
        with pytest.raises(RuntimeError, match="Offline test guard"):
            socket.create_connection(("example.com", 80), timeout=1)

    def test_blocks_requests(self) -> None:
        with pytest.raises(RuntimeError, match="Offline test guard"):
            requests.get("https://example.com", timeout=1)

    def test_blocks_httpx(self) -> None:
        with pytest.raises(RuntimeError, match="Offline test guard"):
            httpx.get("https://example.com", timeout=1)

    def test_blocks_yfinance(self) -> None:
        with pytest.raises(RuntimeError, match="Offline test guard"):
            yf.download("NVDA", period="5d")

    def test_blocks_curl_cffi_and_dns(self) -> None:
        from curl_cffi import requests as curl_requests

        with pytest.raises(RuntimeError, match="Offline test guard"):
            curl_requests.get("https://example.com", timeout=1)

        with pytest.raises(RuntimeError, match="Offline test guard"):
            socket.getaddrinfo("example.com", 443)

    def test_blocks_live_market_feed_refresh(self) -> None:
        from alphacouncil.data.live_feed import LiveMarketFeed

        with pytest.raises(RuntimeError, match="Offline test guard"):
            LiveMarketFeed.get_instance().refresh_snapshot()

    def test_strips_api_key_env_vars(self) -> None:
        assert "GOOGLE_API_KEY" not in os.environ
        assert "TAVILY_API_KEY" not in os.environ
        assert "OPENAI_API_KEY" not in os.environ


class TestPackagingAndSchemas:
    """Verify local VolSense integration, universe integrity, and Pydantic schemas."""

    def test_volsense_sector_map_loads_offline(self) -> None:
        sector_map = get_sector_map("v507")
        assert isinstance(sector_map, dict)
        assert len(sector_map) > 100
        assert "NVDA" in sector_map
        assert "SPY" in sector_map

    def test_universe_contains_core_tickers_without_duplicates(self) -> None:
        assert len(V507_UNIVERSE) > 500
        assert len(V507_UNIVERSE) == len(set(V507_UNIVERSE))
        for symbol in ("NVDA", "AAPL", "SPY"):
            assert symbol in V507_UNIVERSE

    def test_pydantic_schemas_validate_fixtures(
        self,
        sample_technical_signal: TechnicalSignal,
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        assert sample_technical_signal.signal == "BUY"
        assert 0.0 <= sample_technical_signal.confidence <= 1.0
        assert sample_sector_intel.risk_level == "LOW"
        assert sample_sector_intel.expanded_news is not None
        assert isinstance(sample_sector_intel.expanded_news[0], NewsStory)
        assert sample_risk_assessment.verdict == "APPROVED"

    def test_pydantic_schemas_reject_invalid_literals(self) -> None:
        with pytest.raises(ValidationError):
            TechnicalSignal(
                ticker="NVDA",
                signal="YOLO",  # type: ignore[arg-type]
                confidence=0.9,
                regime="Normal",
                key_drivers=[],
                reasoning="invalid",
            )

        with pytest.raises(ValidationError):
            RiskAssessment(
                verdict="MAYBE",  # type: ignore[arg-type]
                reason="invalid",
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=5,
            )

    def test_langchain_tool_decorator_invokes_offline(self) -> None:
        @tool
        def add_numbers(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        assert add_numbers.invoke({"a": 2, "b": 3}) == 5


class TestExecutionAndRiskRules:
    """Verify deterministic risk headroom and isolated paper portfolio execution."""

    def test_default_risk_limits(self) -> None:
        assert DEFAULT_LIMITS.MAX_SECTOR_EXPOSURE == pytest.approx(0.30)
        assert DEFAULT_LIMITS.MAX_SINGLE_POSITION == pytest.approx(0.10)
        assert DEFAULT_LIMITS.MIN_CASH_BUFFER == pytest.approx(10000.0)
        assert DEFAULT_LIMITS.MAX_DAILY_DRAWDOWN == pytest.approx(0.02)

    def test_compute_position_headroom_respects_single_position_cap(
        self,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        fresh_state = PortfolioState(
            cash_balance=100000.0,
            holdings={},
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        headroom = compute_position_headroom(
            ticker="NVDA",
            price=120.0,
            state=fresh_state,
            price_lookup=mock_price_lookup,
        )
        # 10% single-position cap on $100k = $10,000 -> int(10000 / 120) = 83 shares.
        assert headroom["total_equity"] == pytest.approx(100000.0)
        assert headroom["single_position_max_qty"] == 83
        assert headroom["max_qty"] == 83

    @pytest.mark.parametrize("bad_price", [0.0, -50.0, math.nan])
    def test_compute_position_headroom_guards_invalid_prices(
        self,
        bad_price: float,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        fresh_state = PortfolioState(
            cash_balance=100000.0,
            holdings={},
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        headroom = compute_position_headroom(
            ticker="NVDA",
            price=bad_price,
            state=fresh_state,
            price_lookup=mock_price_lookup,
        )
        assert headroom["max_qty"] == 0

    def test_portfolio_buy_sell_and_limit_rejection(
        self,
        isolated_portfolio: PortfolioService,
        tmp_path: Path,
    ) -> None:
        # Ensure persistence is strictly isolated inside tmp_path.
        assert Path(isolated_portfolio.file_path).parent == tmp_path
        assert isolated_portfolio.get_cash() == pytest.approx(100000.0)

        # Valid BUY within 10% single-position cap (50 * $120 = $6,000 <= $10,000).
        buy_msg = isolated_portfolio.execute_trade("NVDA", "BUY", 50, 120.0)
        assert "FILLED" in buy_msg
        assert isolated_portfolio.get_cash() == pytest.approx(94000.0)
        holding = isolated_portfolio.get_holding("NVDA")
        assert holding is not None
        assert holding.quantity == 50
        assert holding.avg_price == pytest.approx(120.0)

        # Excessive BUY breaching single-position cap must be rejected without mutating state.
        reject_msg = isolated_portfolio.execute_trade("NVDA", "BUY", 100, 120.0)
        assert "REJECTED" in reject_msg
        assert isolated_portfolio.get_holding("NVDA").quantity == 50  # type: ignore[union-attr]

        # Partial SELL computes exact realized P&L: 20 * ($135 - $120) = +$300.
        sell_msg = isolated_portfolio.execute_trade("NVDA", "SELL", 20, 135.0)
        assert "FILLED" in sell_msg
        assert isolated_portfolio.get_holding("NVDA").quantity == 30  # type: ignore[union-attr]
        assert isolated_portfolio.get_cash() == pytest.approx(96700.0)
        assert isolated_portfolio.get_state().trade_history[-1].pnl == pytest.approx(300.0)

        # Selling more than held is rejected.
        oversell_msg = isolated_portfolio.execute_trade("NVDA", "SELL", 999, 135.0)
        assert "REJECTED" in oversell_msg


class TestSentimentCacheAndMockLLM:
    """Verify TTL sentiment caching and deterministic MockLLM helper."""

    def test_sentiment_cache_set_get_and_expiry(
        self,
        isolated_sentiment_cache: SentimentCache,
        sample_sector_intel: SectorIntel,
    ) -> None:
        assert isolated_sentiment_cache.get("nvda") is None
        isolated_sentiment_cache.set("nvda", sample_sector_intel)
        cached = isolated_sentiment_cache.get("NVDA")
        assert cached == sample_sector_intel

        # Force expiration and confirm eviction.
        isolated_sentiment_cache._cache["NVDA"]["expires_at"] = datetime.now() - timedelta(
            seconds=1
        )
        assert isolated_sentiment_cache.get("NVDA") is None

    def test_mock_llm_factory_supports_chaining(
        self,
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_vol_payload: Dict[str, Any],
    ) -> None:
        llm = mock_llm_factory(sample_technical_signal)
        chain = llm.bind_tools([]).with_structured_output(TechnicalSignal)
        result = chain.invoke({"ticker": sample_vol_payload["ticker"]})
        assert result == sample_technical_signal
        assert len(llm.calls) == 1
