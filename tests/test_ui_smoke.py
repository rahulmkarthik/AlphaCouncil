"""Headless Streamlit AppTest smoke tests for Home and War Room pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from streamlit.testing.v1 import AppTest

from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.schema import RiskAssessment, SectorIntel, TechnicalSignal
from alphacouncil.services import CouncilService

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_home_page_renders_offline_with_injected_service(
    isolated_portfolio: PortfolioService,
    mock_price_lookup: Callable[[str], Optional[float]],
) -> None:
    svc = CouncilService(
        portfolio_service=isolated_portfolio,
        price_lookup=mock_price_lookup,
    )
    at = AppTest.from_file(str(_REPO_ROOT / "app" / "Home.py"), default_timeout=15)
    at.session_state["_council_service_override"] = svc
    at.run()

    assert not at.exception
    assert any("Morning Briefing" in t.value for t in at.title)
    assert len(at.metric) == 3
    assert at.metric[0].value == "$100,000.00"


def test_war_room_convenes_mocked_council_offline(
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
        search_fn=lambda query, limit: [
            {"content": "AI capex grows", "url": "https://reuters.com/ai"}
        ],
    )
    at = AppTest.from_file(
        str(_REPO_ROOT / "app" / "pages" / "4_⚔️_War_Room.py"),
        default_timeout=15,
    )
    at.session_state["_council_service_override"] = svc
    at.run()
    assert not at.exception

    # Click "Convene Council" in sidebar and verify debate renders cleanly.
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert "war_room_result" in at.session_state
    assert at.session_state["war_room_result"].ticker == "NVDA"
    assert at.session_state["war_room_result"].risk_assessment.verdict == "APPROVED"
