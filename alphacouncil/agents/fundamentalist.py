"""Fundamentalist agent: sector/ticker event risk and batched LLM news enrichment."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from volsense_inference.sector_mapping import get_sector_map

from alphacouncil.config import AppSettings, get_settings
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.llm import LLMBudgetExceededError, LLMCallBudget, get_llm
from alphacouncil.schema import NewsEnrichmentBatch, NewsStory, SectorIntel
from alphacouncil.tools.search_tools import search_tavily

logger = logging.getLogger(__name__)

SearchFn = Callable[[str, int], List[Dict[str, Any]]]

_SOURCE_MAP = {
    "bloomberg.com": "Bloomberg",
    "reuters.com": "Reuters",
    "wsj.com": "Wall Street Journal",
    "cnbc.com": "CNBC",
    "ft.com": "Financial Times",
    "marketwatch.com": "MarketWatch",
    "forbes.com": "Forbes",
    "seekingalpha.com": "Seeking Alpha",
    "yahoo.com": "Yahoo Finance",
    "benzinga.com": "Benzinga",
    "investopedia.com": "Investopedia",
    "thestreet.com": "TheStreet",
    "barrons.com": "Barron's",
    "investors.com": "Investor's Business Daily",
    "fool.com": "Motley Fool",
}

_POSITIVE_KEYWORDS = ("acquisition", "growth", "beats", "surge", "rally", "gains", "expands")
_NEGATIVE_KEYWORDS = ("layoffs", "decline", "loss", "lawsuit", "fall", "drops", "cuts")

RESTRICTED_PROMPT = """You are 'The Fundamentalist'.
You will receive sector or ticker news search results.

Analyze them and return:
- sector: The sector name
- risk_level: HIGH, MEDIUM, or LOW
- major_events: List of 3-5 brief one-sentence summaries of key events
- sentiment_score: Overall sentiment from -1.0 (bearish) to 1.0 (bullish)
- relevance_to_ticker: How these events affect the specific ticker
- expanded_news: Leave as null

Keep it concise."""

BATCH_ENRICHMENT_PROMPT = """You are 'The Fundamentalist', a financial news analyst.
You will receive a JSON list of raw search snippets with their source and URL.
For EACH item, produce a NewsStory object with:
- headline: Clear, concise financial headline
- summary: 2-4 sentence summary explaining its market significance
- source: Preserve the provided source string
- url: Preserve the provided URL string
- sentiment: "Positive", "Negative", or "Neutral"
  * Positive: growth, expansion, earnings beats, gains, bullish outlook
  * Negative: layoffs, losses, regulatory risk, lawsuits, declines, bearish outlook
  * Neutral: purely factual with no directional implication

Return a NewsEnrichmentBatch containing all enriched stories in order."""


@lru_cache(maxsize=4)
def _get_sector_map(universe_version: str) -> Dict[str, str]:
    try:
        return get_sector_map(universe_version)
    except Exception as exc:
        logger.warning("Could not load VolSense sector_map (%s): %s", universe_version, exc)
        return {}


def get_sector_for_ticker(ticker: str, settings: Optional[AppSettings] = None) -> str:
    """Resolve sector for a ticker using VolSense mapping, falling back to 'Technology'."""
    cfg = settings or get_settings()
    return _get_sector_map(cfg.volsense_universe_version).get(ticker.upper(), "Technology")


def extract_source(url: str) -> str:
    """Extract a human-readable publication name from a URL."""
    try:
        domain = urlparse(url).netloc.replace("www.", "")
        for key, value in _SOURCE_MAP.items():
            if key in domain:
                return value
        prefix = domain.split(".")[0]
        return prefix.capitalize() if prefix else "Market News"
    except Exception:
        return "Market News"


def _keyword_sentiment(content: str) -> str:
    lowered = content.lower()
    if any(word in lowered for word in _POSITIVE_KEYWORDS):
        return "Positive"
    if any(word in lowered for word in _NEGATIVE_KEYWORDS):
        return "Negative"
    return "Neutral"


def search_sector_news(
    sector: str,
    limit: int = 10,
    search_fn: Optional[SearchFn] = None,
) -> List[Dict[str, Any]]:
    """Search for broad sector-wide news."""
    fn = search_fn or search_tavily
    query = f"{sector} sector news latest market trends earnings regulations announcements"
    return fn(query, limit)


def search_ticker_news(
    ticker: str,
    sector: str,
    limit: int = 10,
    search_fn: Optional[SearchFn] = None,
) -> List[Dict[str, Any]]:
    """Search for ticker-specific news."""
    fn = search_fn or search_tavily
    query = f"{ticker} stock news latest announcements earnings acquisitions mergers {sector}"
    return fn(query, limit)


def create_expanded_news_stories(
    search_results: List[Dict[str, Any]],
    sector: str,
    ticker: str,
    mode: str,
    *,
    llm: Optional[Any] = None,
    settings: Optional[AppSettings] = None,
    budget: Optional[LLMCallBudget] = None,
) -> List[NewsStory]:
    """Enrich search results into NewsStory records using ONE batched structured LLM call."""
    if not search_results:
        return []

    cfg = settings or get_settings()
    capped = search_results[: cfg.max_news_results_expanded]
    context = f"the {sector} sector" if mode == "Sector Scan" else ticker

    normalized_items = [
        {
            "content": str(item.get("content") or item.get("snippet") or ""),
            "url": str(item.get("url") or "https://markets.example.com"),
            "source": extract_source(str(item.get("url") or "https://markets.example.com")),
        }
        for item in capped
    ]

    model = (
        llm
        if llm is not None
        else get_llm(cfg, temperature=cfg.llm_temperature_research, budget=budget)
    )
    try:
        batch_runnable = model.with_structured_output(NewsEnrichmentBatch)
        prompt = (
            f"Context: {context} (mode={mode}).\n"
            f"Raw search items:\n{json.dumps(normalized_items, indent=2)}"
        )
        batch = batch_runnable.invoke(
            [SystemMessage(content=BATCH_ENRICHMENT_PROMPT), HumanMessage(content=prompt)]
        )
        if isinstance(batch, NewsEnrichmentBatch) and batch.stories:
            return batch.stories
    except LLMBudgetExceededError:
        raise
    except Exception as exc:
        logger.warning(
            "Batched news enrichment failed for %s (%s); using keyword fallback.",
            context,
            exc,
        )

    # Deterministic fallback when LLM enrichment fails or returns empty.
    fallback_stories: List[NewsStory] = []
    for item in normalized_items:
        content = item["content"]
        sentiment = _keyword_sentiment(content)
        fallback_stories.append(
            NewsStory(
                headline=content[:100] if len(content) > 100 else (content or f"{context} update"),
                summary=content if len(content) > 50 else f"News update regarding {context}.",
                source=item["source"],
                url=item["url"],
                sentiment=sentiment,  # type: ignore[arg-type]
            )
        )
    return fallback_stories


def fundamentalist_agent(
    state: Dict[str, Any],
    *,
    llm: Optional[Any] = None,
    search_fn: Optional[SearchFn] = None,
    sentiment_cache: Optional[SentimentCache] = None,
    settings: Optional[AppSettings] = None,
    budget: Optional[LLMCallBudget] = None,
) -> Dict[str, Any]:
    """Analyze sector or ticker event risk with TTL caching and batched news enrichment."""
    cfg = settings or get_settings()
    ticker = state["ticker"].upper()
    expanded = bool(state.get("expanded", False))
    mode = state.get("mode", "Ticker Deep Dive")
    use_cache = bool(state.get("use_cache", True))
    cache = sentiment_cache if sentiment_cache is not None else SentimentCache.get_instance()

    sector = (
        state["sector"]
        if (mode == "Sector Scan" and state.get("sector"))
        else get_sector_for_ticker(ticker, cfg)
    )
    suffix = "exp" if expanded else "res"
    cache_key = f"SECTOR:{sector}:{suffix}" if mode == "Sector Scan" else f"{ticker}:{suffix}"

    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.info("Fundamentalist cache hit for %s", cache_key)
            return {"fundamental_signal": cached}

    limit = cfg.max_news_results_expanded if expanded else cfg.max_news_results_restricted
    if mode == "Sector Scan":
        search_results = search_sector_news(sector, limit=limit, search_fn=search_fn)
    else:
        search_results = search_ticker_news(ticker, sector, limit=limit, search_fn=search_fn)

    if expanded:
        expanded_news = create_expanded_news_stories(
            search_results, sector, ticker, mode, llm=llm, settings=cfg, budget=budget
        )
        sentiment_values = {"Positive": 0.5, "Negative": -0.5, "Neutral": 0.0}
        avg_sentiment = (
            sum(sentiment_values.get(s.sentiment, 0.0) for s in expanded_news) / len(expanded_news)
            if expanded_news
            else 0.0
        )
        if avg_sentiment < -0.15:
            risk_level = "HIGH"
        elif avg_sentiment > 0.15:
            risk_level = "LOW"
        else:
            risk_level = "MEDIUM"

        relevance_msg = (
            f"The {sector} sector trends will impact all related stocks including {ticker}."
            if mode == "Sector Scan"
            else f"{ticker}'s performance is directly affected by these recent developments."
        )
        intel = SectorIntel(
            sector=sector,
            risk_level=risk_level,  # type: ignore[arg-type]
            major_events=[story.headline for story in expanded_news[:5]],
            sentiment_score=round(avg_sentiment, 2),
            relevance_to_ticker=relevance_msg,
            expanded_news=expanded_news,
        )
        if expanded_news:
            cache.set(cache_key, intel)
        return {"fundamental_signal": intel}

    model = (
        llm
        if llm is not None
        else get_llm(cfg, temperature=cfg.llm_temperature_research, budget=budget)
    )
    runnable = model.with_structured_output(SectorIntel)
    messages = [
        HumanMessage(
            content=(
                f"Analyze sector risks for {ticker} (sector={sector}). "
                f"Search results: {json.dumps(search_results, indent=2)}"
            )
        )
    ]
    response = runnable.invoke([SystemMessage(content=RESTRICTED_PROMPT)] + messages)
    if isinstance(response, SectorIntel):
        cache.set(cache_key, response)
    return {"fundamental_signal": response}
