"""Single source of truth for LangGraph AgentState."""

from __future__ import annotations

from typing import Annotated, Any, Dict, Optional, TypedDict

from langgraph.graph.message import add_messages

from alphacouncil.schema import (
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
    TradeRequest,
)


class AgentState(TypedDict, total=False):
    """Shared typed state passed across Technician, Fundamentalist, and Risk Manager nodes."""

    messages: Annotated[list, add_messages]
    ticker: str
    mode: str
    expanded: bool
    sector: Optional[str]
    use_cache: bool
    trade_request: Optional[TradeRequest]
    technical_signal: Optional[TechnicalSignal]
    fundamental_signal: Optional[SectorIntel]
    risk_assessment: Optional[RiskAssessment]
    raw_vol_data: Optional[Dict[str, Any]]
