"""Unit tests for the Milestone 4 Pydantic CouncilService facade."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import pytest

from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.schema import (
    CouncilRunResult,
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
    TradeRequest,
)
from alphacouncil.services import CouncilService, PortfolioSnapshot


def test_council_service_analyze_ticker_end_to_end(
    mock_llm_factory: Callable[[Any], Any],
    sample_technical_signal: TechnicalSignal,
    sample_sector_intel: SectorIntel,
    sample_risk_assessment: RiskAssessment,
    sample_vol_payload: Dict[str, Any],
    isolated_portfolio: PortfolioService,
    mock_price_lookup: Callable[[str], Optional[float]],
    isolated_sentiment_cache: SentimentCache,
) -> None:
    svc = CouncilService(
        portfolio_service=isolated_portfolio,
        price_lookup=mock_price_lookup,
        sentiment_cache=isolated_sentiment_cache,
        technician_llm=mock_llm_factory(sample_technical_signal),
        fundamentalist_llm=mock_llm_factory(sample_sector_intel),
        risk_llm=mock_llm_factory(sample_risk_assessment),
        vol_fetcher=lambda ticker: sample_vol_payload,
        search_fn=lambda query, limit: [{"content": "Bullish AI demand", "url": "https://reuters.com/1"}],
    )

    result = svc.analyze_ticker("nvda")
    assert isinstance(result, CouncilRunResult)
    assert result.ticker == "NVDA"
    assert result.technical_signal == sample_technical_signal
    assert result.fundamental_signal == sample_sector_intel
    assert result.risk_assessment is not None
    assert result.risk_assessment.verdict == "APPROVED"
    assert result.llm_calls_used == 3


def test_council_service_evaluate_execute_and_snapshot(
    mock_llm_factory: Callable[[Any], Any],
    sample_risk_assessment: RiskAssessment,
    isolated_portfolio: PortfolioService,
    mock_price_lookup: Callable[[str], Optional[float]],
) -> None:
    svc = CouncilService(
        portfolio_service=isolated_portfolio,
        price_lookup=mock_price_lookup,
        risk_llm=mock_llm_factory(sample_risk_assessment),
    )

    req = TradeRequest(ticker="NVDA", action="BUY", quantity=40, manual_override=True)
    assessment = svc.evaluate_trade(req)
    assert assessment.verdict == "APPROVED"
    assert assessment.approved_quantity == 40

    fill = svc.execute_trade(req)
    assert fill.status == "FILLED"
    assert fill.quantity == 40
    assert fill.price == pytest.approx(120.0)

    snapshot = svc.get_portfolio_snapshot()
    assert isinstance(snapshot, PortfolioSnapshot)
    assert snapshot.active_positions == 1
    assert snapshot.cash_balance == pytest.approx(95200.0)
    assert snapshot.holdings_value == pytest.approx(4800.0)
    assert snapshot.total_equity == pytest.approx(100000.0)
    assert snapshot.positions[0].ticker == "NVDA"


def test_council_service_rejects_execute_when_price_missing(
    isolated_portfolio: PortfolioService,
) -> None:
    svc = CouncilService(
        portfolio_service=isolated_portfolio,
        price_lookup=lambda ticker: None,
    )
    res = svc.execute_trade(TradeRequest(ticker="NVDA", action="BUY", quantity=10))
    assert res.status == "REJECTED"
    assert "unavailable" in res.message.lower()
