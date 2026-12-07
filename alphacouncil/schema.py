"""Pydantic v2 domain schemas for AlphaCouncil agents, requests, and council outputs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TechnicalSignal(BaseModel):
    """Structured output from the Technician agent."""

    ticker: str
    signal: Literal["BUY", "SELL", "WAIT", "HEDGE", "STRONG_BUY", "STRONG_SELL"]
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0-1.0) derived from signal strength",
    )
    regime: str = Field(description="Volatility Regime (e.g. 'Spike', 'Normal', 'Calm')")
    key_drivers: List[str] = Field(
        description="Top reasons (e.g. 'Positive 20d Trend', 'Term Structure Inversion')"
    )
    reasoning: str = Field(description="Concise summary of the trade rationale")


class NewsStory(BaseModel):
    """Single enriched financial news item."""

    headline: str = Field(description="The news headline")
    summary: str = Field(description="A concise summary of the news story")
    source: str = Field(description="The news source (e.g., 'Reuters', 'Bloomberg')")
    url: str = Field(description="URL to the original article")
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Sentiment of the story"
    )


class NewsEnrichmentBatch(BaseModel):
    """Batched structured output for enriching multiple news stories in one LLM call."""

    stories: List[NewsStory] = Field(default_factory=list)


class SectorIntel(BaseModel):
    """Structured output from the Fundamentalist agent."""

    sector: str
    risk_level: Literal["HIGH", "MEDIUM", "LOW"]
    major_events: List[str] = Field(
        description="List of specific earnings, regulatory, or macro events found"
    )
    sentiment_score: float = Field(
        ge=-1.0,
        le=1.0,
        description="-1.0 (Bearish) to 1.0 (Bullish)",
    )
    relevance_to_ticker: str = Field(
        description="How these sector-wide events specifically affect the requested ticker."
    )
    expanded_news: Optional[List[NewsStory]] = Field(
        default=None,
        description="Detailed news stories (only populated in expanded mode)",
    )


class RiskAssessment(BaseModel):
    """Structured output from the Risk Manager agent."""

    verdict: Literal["APPROVED", "REJECTED", "MODIFIED"]
    reason: str = Field(description="Explanation for the verdict")
    approved_quantity: int = Field(
        ge=0,
        description="Number of shares approved (0 if rejected)",
    )
    max_exposure_allowed: float = Field(
        ge=0.0,
        description="The dollar limit calculated for this trade",
    )
    risk_score: int = Field(
        ge=1,
        le=10,
        description="1-10 scale of trade danger",
    )


class TradeRequest(BaseModel):
    """Typed trade request passed into the Risk Manager or CouncilService."""

    ticker: str
    action: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0)
    manual_override: bool = Field(default=False)


class CouncilRunResult(BaseModel):
    """Typed summary of an end-to-end AlphaCouncil graph invocation."""

    ticker: str
    technical_signal: Optional[TechnicalSignal] = None
    fundamental_signal: Optional[SectorIntel] = None
    risk_assessment: Optional[RiskAssessment] = None
    raw_vol_data: Optional[Dict[str, Any]] = None
    llm_calls_used: int = Field(default=0, ge=0)
