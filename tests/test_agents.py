"""Unit tests for decoupled Technician, Fundamentalist, and Risk Manager agents."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import pytest

from alphacouncil.agents.fundamentalist import (
    extract_source,
    fundamentalist_agent,
)
from alphacouncil.agents.risk_manager import risk_manager_agent
from alphacouncil.agents.technician import technician_agent
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService, TradeRecord
from alphacouncil.schema import (
    NewsEnrichmentBatch,
    NewsStory,
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
    TradeRequest,
)


class TestTechnicianAgent:
    def test_fetches_vol_data_once_and_returns_signal(
        self,
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_vol_payload: Dict[str, Any],
    ) -> None:
        fetch_calls: List[str] = []

        def fake_vol_fetcher(ticker: str) -> Dict[str, Any]:
            fetch_calls.append(ticker)
            return sample_vol_payload

        llm = mock_llm_factory(sample_technical_signal)
        result = technician_agent(
            {"ticker": "nvda"},
            llm=llm,
            vol_fetcher=fake_vol_fetcher,
        )

        assert fetch_calls == ["NVDA"]
        assert result["technical_signal"] == sample_technical_signal
        assert result["raw_vol_data"] == sample_vol_payload
        assert len(llm.calls) == 1


class TestFundamentalistAgent:
    def test_extract_source_known_and_unknown_domains(self) -> None:
        assert extract_source("https://www.reuters.com/markets/nvda") == "Reuters"
        assert extract_source("https://www.bloomberg.com/news/1") == "Bloomberg"
        assert extract_source("https://techcrunch.com/ai") == "Techcrunch"

    def test_restricted_mode_uses_and_populates_sentiment_cache(
        self,
        mock_llm_factory: Callable[[Any], Any],
        sample_sector_intel: SectorIntel,
        isolated_sentiment_cache: SentimentCache,
    ) -> None:
        search_calls = 0

        def fake_search(query: str, limit: int) -> List[Dict[str, Any]]:
            nonlocal search_calls
            search_calls += 1
            return [{"content": "NVDA beats earnings", "url": "https://reuters.com/nvda"}]

        llm = mock_llm_factory(sample_sector_intel)
        first = fundamentalist_agent(
            {"ticker": "NVDA", "expanded": False},
            llm=llm,
            search_fn=fake_search,
            sentiment_cache=isolated_sentiment_cache,
        )
        assert first["fundamental_signal"] == sample_sector_intel
        assert search_calls == 1
        assert len(llm.calls) == 1

        # Second call hits cache: 0 additional search or LLM calls.
        second = fundamentalist_agent(
            {"ticker": "NVDA", "expanded": False},
            llm=llm,
            search_fn=fake_search,
            sentiment_cache=isolated_sentiment_cache,
        )
        assert second["fundamental_signal"] == sample_sector_intel
        assert search_calls == 1
        assert len(llm.calls) == 1

    def test_expanded_mode_batches_enrichment_into_single_llm_call(
        self,
        mock_llm_factory: Callable[[Any], Any],
        isolated_sentiment_cache: SentimentCache,
    ) -> None:
        raw_results = [
            {"content": "NVDA beats revenue estimates", "url": "https://reuters.com/1"},
            {"content": "Cloud AI demand surges", "url": "https://bloomberg.com/2"},
            {"content": "New GPU architecture announced", "url": "https://cnbc.com/3"},
        ]
        batch = NewsEnrichmentBatch(
            stories=[
                NewsStory(
                    headline=f"Headline {i}",
                    summary=f"Summary {i}",
                    source="Reuters",
                    url=item["url"],
                    sentiment="Positive",
                )
                for i, item in enumerate(raw_results, start=1)
            ]
        )
        llm = mock_llm_factory(batch)
        result = fundamentalist_agent(
            {"ticker": "NVDA", "expanded": True, "mode": "Ticker Deep Dive"},
            llm=llm,
            search_fn=lambda q, limit: raw_results,
            sentiment_cache=isolated_sentiment_cache,
        )

        intel: SectorIntel = result["fundamental_signal"]
        assert len(llm.calls) == 1  # Batched: 1 call instead of 3!
        assert intel.risk_level == "LOW"
        assert intel.sentiment_score == pytest.approx(0.5)
        assert intel.expanded_news is not None
        assert len(intel.expanded_news) == 3

    def test_expanded_mode_keyword_fallback_on_llm_error(
        self,
        isolated_sentiment_cache: SentimentCache,
    ) -> None:
        class FailingLLM:
            def with_structured_output(self, schema: Any) -> "FailingLLM":
                return self

            def invoke(self, payload: Any) -> Any:
                raise RuntimeError("Simulated LLM outage")

        raw_results = [
            {"content": "Major regulatory lawsuit and layoffs hit sector", "url": "https://wsj.com/1"},
            {"content": "Stock drops sharply on earnings loss", "url": "https://reuters.com/2"},
        ]
        result = fundamentalist_agent(
            {"ticker": "NVDA", "expanded": True, "mode": "Ticker Deep Dive"},
            llm=FailingLLM(),
            search_fn=lambda q, limit: raw_results,
            sentiment_cache=isolated_sentiment_cache,
        )

        intel: SectorIntel = result["fundamental_signal"]
        assert intel.risk_level == "HIGH"
        assert intel.sentiment_score == pytest.approx(-0.5)
        assert intel.expanded_news is not None
        assert len(intel.expanded_news) == 2

    def test_expanded_mode_propagates_budget_exceeded_error(
        self,
        isolated_sentiment_cache: SentimentCache,
    ) -> None:
        from alphacouncil.llm import BudgetedLLM, LLMBudgetExceededError, LLMCallBudget

        class DummyLLM:
            def with_structured_output(self, schema: Any) -> "DummyLLM":
                return self

            def invoke(self, payload: Any) -> Any:
                return NewsEnrichmentBatch(stories=[])

        exhausted = LLMCallBudget(max_calls=0)
        budgeted = BudgetedLLM(DummyLLM(), exhausted)
        with pytest.raises(LLMBudgetExceededError):
            fundamentalist_agent(
                {"ticker": "NVDA", "expanded": True},
                llm=budgeted,
                search_fn=lambda q, limit: [{"content": "News", "url": "https://reuters.com/1"}],
                sentiment_cache=isolated_sentiment_cache,
            )


class TestRiskManagerAgent:
    def test_approves_valid_buy_with_typed_trade_request(
        self,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": sample_technical_signal,
                "fundamental_signal": sample_sector_intel,
                "trade_request": TradeRequest(
                    ticker="NVDA", action="BUY", quantity=40, manual_override=True
                ),
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assessment: RiskAssessment = result["risk_assessment"]
        assert assessment.verdict == "APPROVED"
        assert assessment.approved_quantity == 40
        assert len(llm.calls) == 1

    def test_rejects_low_confidence_without_calling_llm(
        self,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
        mock_llm_factory: Callable[[Any], Any],
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        weak_tech = TechnicalSignal(
            ticker="NVDA",
            signal="BUY",
            confidence=0.45,
            regime="Normal",
            key_drivers=["Low edge"],
            reasoning="Weak signal.",
        )
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": weak_tech,
                "fundamental_signal": sample_sector_intel,
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert result["risk_assessment"].verdict == "REJECTED"
        assert "SOFT STOP" in result["risk_assessment"].reason
        assert len(llm.calls) == 0

    def test_rejects_fundamental_veto_without_calling_llm(
        self,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        bearish_fund = SectorIntel(
            sector="Technology",
            risk_level="HIGH",
            major_events=["Antitrust probe"],
            sentiment_score=-0.65,
            relevance_to_ticker="Direct regulatory headwind.",
        )
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": sample_technical_signal,
                "fundamental_signal": bearish_fund,
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert result["risk_assessment"].verdict == "REJECTED"
        assert "High Sector Risk" in result["risk_assessment"].reason
        assert len(llm.calls) == 0

    def test_rejects_daily_drawdown_breach(
        self,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        # Inject a realized loss today exceeding 2% of $100k ($3,000 loss).
        isolated_portfolio.state.trade_history.append(
            TradeRecord(
                timestamp=datetime.now().isoformat(),
                ticker="AAPL",
                action="SELL",
                quantity=50,
                price=140.0,
                total_cost=7000.0,
                pnl=-3000.0,
            )
        )
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": sample_technical_signal,
                "fundamental_signal": sample_sector_intel,
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert result["risk_assessment"].verdict == "REJECTED"
        assert "Daily drawdown limit" in result["risk_assessment"].reason
        assert len(llm.calls) == 0

    def test_sell_order_approves_held_shares_and_rejects_unheld(
        self,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        # Reject selling unheld ticker.
        rej = risk_manager_agent(
            {
                "ticker": "NVDA",
                "trade_request": TradeRequest(
                    ticker="NVDA", action="SELL", quantity=10, manual_override=True
                ),
            },
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert rej["risk_assessment"].verdict == "REJECTED"

        # Buy 20 shares, then request selling 50 -> clamped to 20 and approved.
        isolated_portfolio.execute_trade("NVDA", "BUY", 20, 120.0)
        ok = risk_manager_agent(
            {
                "ticker": "NVDA",
                "trade_request": TradeRequest(
                    ticker="NVDA", action="SELL", quantity=50, manual_override=True
                ),
            },
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert ok["risk_assessment"].verdict == "APPROVED"
        assert ok["risk_assessment"].approved_quantity == 20

    @pytest.mark.parametrize("non_trade_signal", ["WAIT", "HEDGE"])
    def test_wait_and_hedge_signals_never_default_to_buy(
        self,
        non_trade_signal: str,
        isolated_portfolio: PortfolioService,
        mock_price_lookup: Callable[[str], Optional[float]],
        mock_llm_factory: Callable[[Any], Any],
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        tech = TechnicalSignal(
            ticker="NVDA",
            signal=non_trade_signal,  # type: ignore[arg-type]
            confidence=0.90,
            regime="Calm",
            key_drivers=["Neutral vol"],
            reasoning="No directional edge.",
        )
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": tech,
                "fundamental_signal": sample_sector_intel,
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=mock_price_lookup,
        )
        assert result["risk_assessment"].verdict == "REJECTED"
        assert result["risk_assessment"].approved_quantity == 0
        assert "NO TRADE" in result["risk_assessment"].reason
        assert len(llm.calls) == 0

    def test_missing_live_price_rejects_instead_of_fabricating_100(
        self,
        isolated_portfolio: PortfolioService,
        mock_llm_factory: Callable[[Any], Any],
        sample_technical_signal: TechnicalSignal,
        sample_sector_intel: SectorIntel,
        sample_risk_assessment: RiskAssessment,
    ) -> None:
        llm = mock_llm_factory(sample_risk_assessment)
        result = risk_manager_agent(
            {
                "ticker": "NVDA",
                "technical_signal": sample_technical_signal,
                "fundamental_signal": sample_sector_intel,
            },
            llm=llm,
            portfolio_service=isolated_portfolio,
            price_lookup=lambda ticker: None,
        )
        assert result["risk_assessment"].verdict == "REJECTED"
        assert result["risk_assessment"].approved_quantity == 0
        assert "Live price unavailable" in result["risk_assessment"].reason
        assert len(llm.calls) == 0
