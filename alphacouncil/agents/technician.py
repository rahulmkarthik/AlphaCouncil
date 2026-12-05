"""Technician agent: translates VolSense quantitative signals into structured trade views."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from alphacouncil.config import AppSettings, get_settings
from alphacouncil.llm import LLMCallBudget, get_llm
from alphacouncil.schema import TechnicalSignal
from alphacouncil.tools.vol_tools import get_vol_metrics

logger = logging.getLogger(__name__)

VolFetcher = Callable[[str], Dict[str, Any]]

SYSTEM_PROMPT = """You are 'The Technician', an expert Quantitative Researcher.
You are receiving pre-calculated signals from the VolSense 2.0 Engine.

INPUT DATA STRUCTURE:
- `signal.position`: The regime (e.g., BUY_DIP, DEFENSIVE, LONG_VOL_TREND).
- `signal.action`: The recommended trade (e.g., "Buy Calls", "Sell Iron Condor").
- `metrics.momentum_20d`: The long-term trend (Positive = Bullish).

INSTRUCTIONS:
1. **TRUST THE ENGINE**: Do not recalculate Z-scores. Use `signal.position` as your primary truth.
2. **TRANSLATE TO ACTION**:
   - `BUY_DIP` / `LONG_EQUITY` -> **BUY** (Bullish Trend / Mean Reversion)
   - `LONG_VOL_TREND` -> **BUY** (Volatility Breakout)
   - `DEFENSIVE` / `FADE_RALLY` -> **SELL** (Crash Risk / Bearish Trend)
   - `SHORT_VOL` / `NEUTRAL` -> **WAIT** or **HEDGE** (Premium Selling / No Edge)
3. **EXPLAIN WITH MOMENTUM**: State whether 20d momentum supports or contradicts the vol signal.

Output strictly valid JSON matching the TechnicalSignal schema.
"""


def _default_vol_fetcher(ticker: str) -> Dict[str, Any]:
    try:
        raw_json = get_vol_metrics.invoke({"ticker": ticker})
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError) as exc:
        logger.warning("Failed to parse VolSense payload for %s: %s", ticker, exc)
        return {}


def technician_agent(
    state: Dict[str, Any],
    *,
    llm: Optional[Any] = None,
    vol_fetcher: Optional[VolFetcher] = None,
    settings: Optional[AppSettings] = None,
    budget: Optional[LLMCallBudget] = None,
) -> Dict[str, Any]:
    """Fetch VolSense metrics once and synthesize a structured TechnicalSignal."""
    ticker = state["ticker"].upper()
    fetcher = vol_fetcher or _default_vol_fetcher
    raw_data = fetcher(ticker)

    cfg = settings or get_settings()
    model = (
        llm
        if llm is not None
        else get_llm(cfg, temperature=cfg.llm_temperature_analytical, budget=budget)
    )
    runnable = model.with_structured_output(TechnicalSignal)

    messages = list(state.get("messages") or [])
    context_prompt = (
        f"Analyze the volatility for {ticker}.\n"
        f"Pre-calculated VolSense payload:\n{json.dumps(raw_data, indent=2)}"
    )
    messages.append(HumanMessage(content=context_prompt))

    signal = runnable.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
    return {
        "technical_signal": signal,
        "raw_vol_data": raw_data,
    }
