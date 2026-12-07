"""Standardized Tavily news search helpers with error handling."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from alphacouncil.config import get_settings
from alphacouncil.utils.langchain_stub import tool

logger = logging.getLogger(__name__)


def search_tavily(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Execute a Tavily web search and return normalized result dictionaries."""
    settings = get_settings()
    try:
        from tavily import TavilyClient

        api_key = (
            settings.tavily_api_key.get_secret_value()
            if settings.tavily_api_key is not None
            else None
        )
        client = TavilyClient(api_key=api_key) if api_key else TavilyClient()
        response = client.search(query=query, max_results=max_results)
        raw_results = response.get("results", []) if isinstance(response, dict) else []
        return [
            {
                "content": item.get("content", item.get("snippet", "")),
                "url": item.get("url", "https://markets.example.com"),
                "title": item.get("title", ""),
            }
            for item in raw_results
            if isinstance(item, dict)
        ]
    except Exception as exc:
        logger.warning("Tavily search failed for query %r: %s", query, exc)
        return []


@tool("market_news_search")
def market_news_search(query: str) -> str:
    """Search for real-time financial news, earnings dates, or macro events."""
    results = search_tavily(query=query, max_results=3)
    if not results:
        return "No news results available."
    return "\n".join(f"- {res['content']} (Source: {res['url']})" for res in results)
