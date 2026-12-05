"""End-to-end mocked LangGraph tests for AlphaCouncil."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import alphacouncil.graph as graph_module
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.llm import LLMCallBudget
from alphacouncil.schema import RiskAssessment, SectorIntel, TechnicalSignal


def test_graph_module_imports_cleanly_offline() -> None:
    assert graph_module.app is not None


def test_end_to_end_council_graph_with_budget(
    mock_llm_factory: Callable[[Any], Any],
    sample_technical_signal: TechnicalSignal,
    sample_sector_intel: SectorIntel,
    sample_risk_assessment: RiskAssessment,
    sample_vol_payload: Dict[str, Any],
    isolated_portfolio: PortfolioService,
    mock_price_lookup: Callable[[str], Optional[float]],
    isolated_sentiment_cache: SentimentCache,
) -> None:
    budget = LLMCallBudget(max_calls=5)
    compiled = graph_module.build_graph(
        technician_llm=mock_llm_factory(sample_technical_signal),
        fundamentalist_llm=mock_llm_factory(sample_sector_intel),
        risk_llm=mock_llm_factory(sample_risk_assessment),
        vol_fetcher=lambda ticker: sample_vol_payload,
        search_fn=lambda query, limit: [
            {"content": "AI capex grows", "url": "https://reuters.com/ai"}
        ],
        portfolio_service=isolated_portfolio,
        price_lookup=mock_price_lookup,
        sentiment_cache=isolated_sentiment_cache,
        budget=budget,
    )

    result = compiled.invoke({"ticker": "NVDA"})

    assert result["technical_signal"] == sample_technical_signal
    assert result["fundamental_signal"] == sample_sector_intel
    assert result["risk_assessment"].verdict == "APPROVED"
    assert result["raw_vol_data"] == sample_vol_payload
    assert budget.calls_used == 3
