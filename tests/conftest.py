"""Shared pytest fixtures and autouse offline network/LLM-API blocker."""

from __future__ import annotations

import random
import socket
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx
import numpy as np
import pytest
import requests
import yfinance as yf

from alphacouncil.data.live_feed import LiveMarketFeed
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.schema import (
    NewsStory,
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
)

_SENSITIVE_API_ENV_VARS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "TAVILY_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_API_KEY",
)

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", None, ""}


def _offline_error(target: str) -> RuntimeError:
    return RuntimeError(
        f"Offline test guard: outbound network/API call to '{target}' is blocked in tests."
    )


@pytest.fixture(autouse=True)
def block_network_and_llm_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental outbound network, DNS, market-data, or LLM API calls during tests."""
    # 1. Strip live API credentials so no real keys can be used even indirectly.
    for env_var in _SENSITIVE_API_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)

    # 2. Block DNS lookups and TCP/UDP sockets (permit AF_UNIX and loopback).
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def _guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host in _LOOPBACK_HOSTS:
            return real_getaddrinfo(host, *args, **kwargs)
        raise _offline_error(f"socket.getaddrinfo({host!r})")

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        if getattr(self, "family", None) == getattr(socket, "AF_UNIX", None):
            return real_connect(self, address)
        raise _offline_error(f"socket.connect({address!r})")

    def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        if getattr(self, "family", None) == getattr(socket, "AF_UNIX", None):
            return real_connect_ex(self, address)
        raise _offline_error(f"socket.connect_ex({address!r})")

    def _guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        raise _offline_error(f"socket.create_connection({address!r})")

    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _guarded_create_connection)

    # 3. Block high-level HTTP clients (including C-level libcurl via curl_cffi).
    def _blocked_requests(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("requests.Session.request")

    def _blocked_httpx(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("httpx.Client.send")

    async def _blocked_async_httpx(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("httpx.AsyncClient.send")

    def _blocked_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("urllib.request.urlopen")

    monkeypatch.setattr(requests.Session, "request", _blocked_requests)
    monkeypatch.setattr(httpx.Client, "send", _blocked_httpx)
    monkeypatch.setattr(httpx.AsyncClient, "send", _blocked_async_httpx)
    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)

    try:
        from curl_cffi import requests as curl_requests

        def _blocked_curl(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("curl_cffi.requests.Session.request")

        async def _blocked_async_curl(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("curl_cffi.requests.AsyncSession.request")

        monkeypatch.setattr(curl_requests.Session, "request", _blocked_curl)
        monkeypatch.setattr(curl_requests.AsyncSession, "request", _blocked_async_curl)
    except ImportError:
        pass

    try:
        import urllib3

        def _blocked_urllib3(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("urllib3.HTTPConnectionPool.urlopen")

        monkeypatch.setattr(
            urllib3.connectionpool.HTTPConnectionPool, "urlopen", _blocked_urllib3
        )
    except ImportError:
        pass

    try:
        import aiohttp

        async def _blocked_aiohttp(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("aiohttp.ClientSession._request")

        monkeypatch.setattr(aiohttp.ClientSession, "_request", _blocked_aiohttp)
    except ImportError:
        pass

    # 4. Block market-data, LiveMarketFeed refresh, and LLM/search SDK entrypoints.
    def _blocked_yf_download(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("yfinance.download")

    def _blocked_yf_ticker(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("yfinance.Ticker")

    def _blocked_yf_tickers(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("yfinance.Tickers")

    def _blocked_live_refresh(*args: Any, **kwargs: Any) -> Any:
        raise _offline_error("LiveMarketFeed.refresh_snapshot")

    monkeypatch.setattr(yf, "download", _blocked_yf_download)
    monkeypatch.setattr(yf, "Ticker", _blocked_yf_ticker)
    monkeypatch.setattr(yf, "Tickers", _blocked_yf_tickers)
    monkeypatch.setattr(LiveMarketFeed, "refresh_snapshot", _blocked_live_refresh)

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        def _blocked_gemini(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("ChatGoogleGenerativeAI")

        async def _blocked_gemini_async(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("ChatGoogleGenerativeAI (async)")

        for sync_method in ("_generate", "invoke", "_stream", "stream"):
            if hasattr(ChatGoogleGenerativeAI, sync_method):
                monkeypatch.setattr(ChatGoogleGenerativeAI, sync_method, _blocked_gemini)
        for async_method in ("_agenerate", "ainvoke", "_astream", "astream"):
            if hasattr(ChatGoogleGenerativeAI, async_method):
                monkeypatch.setattr(ChatGoogleGenerativeAI, async_method, _blocked_gemini_async)
    except ImportError:
        pass

    try:
        from tavily import AsyncTavilyClient, TavilyClient

        def _blocked_tavily(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("TavilyClient")

        async def _blocked_async_tavily(*args: Any, **kwargs: Any) -> Any:
            raise _offline_error("AsyncTavilyClient")

        for method in ("search", "extract", "qna_search", "get_search_context"):
            if hasattr(TavilyClient, method):
                monkeypatch.setattr(TavilyClient, method, _blocked_tavily)
        for method in ("search", "extract"):
            if hasattr(AsyncTavilyClient, method):
                monkeypatch.setattr(AsyncTavilyClient, method, _blocked_async_tavily)
    except ImportError:
        pass


@pytest.fixture(autouse=True)
def deterministic_seed() -> None:
    """Fix RNG seeds for reproducible unit tests."""
    random.seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_price_map() -> Dict[str, float]:
    """Deterministic equity/ETF reference prices for offline execution tests."""
    return {
        "NVDA": 120.0,
        "AAPL": 200.0,
        "MSFT": 400.0,
        "JPM": 180.0,
        "SPY": 500.0,
    }


@pytest.fixture
def mock_price_lookup(mock_price_map: Dict[str, float]) -> Callable[[str], Optional[float]]:
    """Pure in-memory price lookup callable."""

    def _lookup(ticker: str) -> Optional[float]:
        return mock_price_map.get(ticker.upper())

    return _lookup


@pytest.fixture
def isolated_portfolio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_price_lookup: Callable[[str], Optional[float]],
) -> PortfolioService:
    """Create a PortfolioService backed by a temp JSON file with mocked live prices."""
    from alphacouncil.execution import limits as limits_module

    monkeypatch.setattr(limits_module._market_feed, "get_price", mock_price_lookup)
    return PortfolioService(data_dir=str(tmp_path), filename="paper_portfolio.json")


@pytest.fixture
def isolated_sentiment_cache() -> SentimentCache:
    """Fresh SentimentCache instance isolated from the process-wide singleton."""
    return SentimentCache(ttl_minutes=30)


@pytest.fixture
def sample_technical_signal() -> TechnicalSignal:
    """Deterministic TechnicalSignal fixture."""
    return TechnicalSignal(
        ticker="NVDA",
        signal="BUY",
        confidence=0.85,
        regime="Normal",
        key_drivers=["Positive 20d Trend", "Vol Compression (Z=-1.1)"],
        reasoning="Volatility is compressing with supportive 20-day positive momentum.",
    )


@pytest.fixture
def sample_sector_intel() -> SectorIntel:
    """Deterministic SectorIntel fixture including one enriched NewsStory."""
    return SectorIntel(
        sector="Technology",
        risk_level="LOW",
        major_events=["Cloud capex guidance raised across hyperscalers."],
        sentiment_score=0.45,
        relevance_to_ticker="Strong AI infrastructure demand supports NVDA revenue visibility.",
        expanded_news=[
            NewsStory(
                headline="Hyperscalers Expand AI Data Center Budgets",
                summary=(
                    "Major cloud providers signaled higher capital expenditure for GPU clusters."
                ),
                source="Reuters",
                url="https://reuters.com/technology/ai-capex",
                sentiment="Positive",
            )
        ],
    )


@pytest.fixture
def sample_risk_assessment() -> RiskAssessment:
    """Deterministic RiskAssessment fixture."""
    return RiskAssessment(
        verdict="APPROVED",
        reason="Trade within cash buffer, single-position, and sector exposure limits.",
        approved_quantity=40,
        max_exposure_allowed=10000.0,
        risk_score=3,
    )


@pytest.fixture
def sample_vol_payload() -> Dict[str, Any]:
    """Deterministic VolSense payload matching VolSenseService.get_rich_data()."""
    return {
        "ticker": "NVDA",
        "type": "Equity",
        "sector": "Technology",
        "signal": {
            "position": "BUY_DIP",
            "action": "Buy Calls",
            "strength": 0.82,
        },
        "metrics": {
            "current_vol": 0.42,
            "forecast_1d": 0.40,
            "forecast_5d": 0.39,
            "forecast_10d": 0.38,
            "vol_spread_pct": -0.05,
            "z_score": -1.1,
            "z_score_1d": -0.9,
            "z_score_5d": -1.1,
            "z_score_10d": -1.2,
            "term_spread_10v5": -0.01,
            "momentum_5d": 0.03,
            "momentum_20d": 0.12,
        },
        "context": {
            "regime": "Normal",
            "sector_z_score": -0.4,
            "rank_in_sector": 0.25,
            "heuristic_signal": "BUY_DIP",
        },
        "plot_data": {
            "history": [{"date": "2026-01-02", "realized_vol": 0.42}],
            "forecasts": {"1": 0.40, "5": 0.39, "10": 0.38},
        },
    }


class MockLLM:
    """Minimal deterministic LLM stub supporting bind_tools and with_structured_output."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[Any] = []

    def bind_tools(self, tools: Any) -> "MockLLM":
        return self

    def with_structured_output(self, schema: Any) -> "MockLLM":
        return self

    def invoke(self, payload: Any, **kwargs: Any) -> Any:
        self.calls.append(payload)
        return self._response


@pytest.fixture
def mock_llm_factory() -> Callable[[Any], MockLLM]:
    """Factory returning a deterministic MockLLM configured with a canned response."""

    def _factory(response: Any) -> MockLLM:
        return MockLLM(response=response)

    return _factory
