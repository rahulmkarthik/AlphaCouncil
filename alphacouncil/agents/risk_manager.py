"""Risk Manager agent: deterministic risk gates + structured LLM trade approval."""

from __future__ import annotations

import logging
import math
import re
from datetime import date
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from alphacouncil.config import AppSettings, get_settings
from alphacouncil.data.live_feed import LiveMarketFeed
from alphacouncil.execution.limits import PriceLookup, compute_position_headroom
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.execution.risk_rules import DEFAULT_LIMITS
from alphacouncil.llm import LLMCallBudget, get_llm
from alphacouncil.schema import RiskAssessment, SectorIntel, TechnicalSignal, TradeRequest

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are 'The Risk Manager'.
Your goal is to formalize the approval or rejection of a trade.

INPUT CONTEXT:
- A `VALIDATION_RESULT`: This comes from the hard-coded execution engine.
- If VALIDATION_RESULT is 'REJECTED', you MUST output a REJECTED verdict.
- If VALIDATION_RESULT is 'APPROVED', you may approve.

Output strictly valid JSON matching the RiskAssessment schema.
"""


def _resolve_live_price(
    ticker: str,
    price_lookup: Optional[PriceLookup] = None,
    fallback: Optional[float] = None,
) -> Optional[float]:
    """Fetch the latest finite positive price, or return fallback if unavailable."""
    lookup = price_lookup or LiveMarketFeed.get_instance().get_price
    try:
        raw = lookup(ticker)
        if raw is not None:
            price = float(raw)
            if math.isfinite(price) and price > 0:
                return price
    except (ValueError, TypeError, Exception) as exc:
        logger.debug("Price lookup fallback for %s: %s", ticker, exc)
    return fallback


def _calculate_daily_pnl(state: Any) -> float:
    """Calculate today's realized P&L from trade history (negative for losses)."""
    today_str = date.today().isoformat()
    daily_pnl = 0.0
    for trade in state.trade_history:
        if trade.timestamp[:10] == today_str and trade.pnl is not None:
            daily_pnl += trade.pnl
    return daily_pnl


def _parse_action_and_qty(
    state: Dict[str, Any],
    tech_signal: Optional[TechnicalSignal],
    fund_signal: Optional[SectorIntel],
    live_price: float,
) -> tuple[str, int, bool]:
    """Resolve (action, target_qty, is_manual) from TradeRequest or legacy message/signal."""
    trade_req: Optional[TradeRequest] = state.get("trade_request")
    if trade_req is not None:
        return trade_req.action, max(trade_req.quantity, 0), trade_req.manual_override

    messages = state.get("messages") or []
    is_manual = bool(tech_signal and tech_signal.regime == "MANUAL_OVERRIDE")

    action = "BUY"
    if is_manual and messages:
        last_msg = getattr(messages[-1], "content", "") or ""
        action_match = re.search(r"requests to (\w+)", last_msg, re.IGNORECASE)
        if action_match:
            action = action_match.group(1).upper()
    elif tech_signal is None:
        action = "WAIT"
    elif tech_signal.signal in ("SELL", "STRONG_SELL"):
        action = "SELL"
    elif tech_signal.signal in ("BUY", "STRONG_BUY"):
        action = "BUY"
    else:
        # WAIT or HEDGE signals must NOT silently default to BUY.
        action = tech_signal.signal

    if is_manual and messages:
        last_msg = getattr(messages[-1], "content", "") or ""
        qty_match = re.search(r"requests to \w+ (\d+) shares", last_msg)
        requested_qty = int(qty_match.group(1)) if qty_match else 10
    else:
        base_size = 8000.0 if (tech_signal and tech_signal.confidence >= 0.8) else 5000.0
        if action == "BUY" and fund_signal and fund_signal.risk_level == "MEDIUM":
            base_size *= 0.8
        requested_qty = int(base_size / live_price) if live_price > 0 else 0

    return action, max(requested_qty, 0), is_manual


def risk_manager_agent(
    state: Dict[str, Any],
    *,
    llm: Optional[Any] = None,
    portfolio_service: Optional[PortfolioService] = None,
    price_lookup: Optional[PriceLookup] = None,
    settings: Optional[AppSettings] = None,
    budget: Optional[LLMCallBudget] = None,
) -> Dict[str, Any]:
    """Validate trade against hard/soft risk gates and formalize approval via LLM."""
    ticker = state["ticker"].upper()
    tech_signal: Optional[TechnicalSignal] = state.get("technical_signal")
    fund_signal: Optional[SectorIntel] = state.get("fundamental_signal")

    portfolio = portfolio_service if portfolio_service is not None else PortfolioService()
    state_data = portfolio.get_state()
    live_price = _resolve_live_price(ticker, price_lookup=price_lookup, fallback=None)
    if live_price is None:
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=f"HARD STOP: Live price unavailable for {ticker}.",
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=10,
            )
        }

    action, target_qty, is_manual = _parse_action_and_qty(
        state, tech_signal, fund_signal, live_price
    )

    if action in ("WAIT", "HEDGE"):
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=f"NO TRADE: Technician signal is {action}; no directional order generated.",
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=1,
            )
        }

    if action not in ("BUY", "SELL"):
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=f"HARD STOP: Unsupported trade action '{action}'.",
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=10,
            )
        }

    # --- SELL ORDERS ---
    if action == "SELL":
        position = state_data.holdings.get(ticker)
        if not position:
            return {
                "risk_assessment": RiskAssessment(
                    verdict="REJECTED",
                    reason=f"HARD STOP: No position in {ticker} to sell.",
                    approved_quantity=0,
                    max_exposure_allowed=0.0,
                    risk_score=10,
                )
            }

        approved_qty = min(position.quantity, target_qty)
        if approved_qty <= 0:
            return {
                "risk_assessment": RiskAssessment(
                    verdict="REJECTED",
                    reason="HARD STOP: No shares available to sell.",
                    approved_quantity=0,
                    max_exposure_allowed=0.0,
                    risk_score=10,
                )
            }

        proceeds = approved_qty * live_price
        return {
            "risk_assessment": RiskAssessment(
                verdict="APPROVED",
                reason=(
                    f"SELL order approved for {approved_qty} shares. "
                    f"Estimated proceeds: ${proceeds:,.2f}"
                ),
                approved_quantity=approved_qty,
                max_exposure_allowed=proceeds,
                risk_score=2,
            )
        }

    # --- BUY ORDERS ---
    # 0. HARD STOP: Daily Drawdown Check
    daily_pnl = _calculate_daily_pnl(state_data)
    total_equity = state_data.cash_balance + sum(
        pos.quantity
        * (
            _resolve_live_price(t, price_lookup=price_lookup, fallback=pos.avg_price)
            or pos.avg_price
        )
        for t, pos in state_data.holdings.items()
    )
    if total_equity > 0 and daily_pnl / total_equity < -DEFAULT_LIMITS.MAX_DAILY_DRAWDOWN:
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=(
                    f"HARD STOP: Daily drawdown limit ({DEFAULT_LIMITS.MAX_DAILY_DRAWDOWN:.0%}) "
                    f"exceeded. Current loss: {daily_pnl / total_equity:.1%}"
                ),
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=10,
            )
        }

    # 1. SOFT GATES: Strategy Quality
    if tech_signal and tech_signal.confidence < 0.60:
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=(
                    f"SOFT STOP: Technician confidence too low ({tech_signal.confidence:.0%}). "
                    "Consider waiting for stronger signal."
                ),
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=4,
            )
        }

    if fund_signal and fund_signal.risk_level == "HIGH" and fund_signal.sentiment_score < -0.2:
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=(
                    f"SOFT STOP: High Sector Risk + Negative Sentiment "
                    f"({fund_signal.sentiment_score:.2f}). Avoid new positions."
                ),
                approved_quantity=0,
                max_exposure_allowed=0.0,
                risk_score=8,
            )
        }

    # 2. HARD STOP: Position, Sector, and Cash-Buffer Headroom
    limits = compute_position_headroom(
        ticker, live_price, state=state_data, price_lookup=price_lookup
    )
    if target_qty <= 0 or target_qty > limits["max_qty"]:
        max_allowed = limits["max_qty"]
        limit_reasons = []
        if limits["cash_max_qty"] < target_qty:
            limit_reasons.append(
                f"Cash: {limits['cash_max_qty']} shares "
                f"(after ${DEFAULT_LIMITS.MIN_CASH_BUFFER:,.0f} buffer)"
            )
        if limits["sector_max_qty"] < target_qty and limits["total_equity"] > 0:
            limit_reasons.append(
                f"{limits['sector']} sector: {limits['sector_max_qty']} shares "
                f"({limits['sector_limit_pct']:.0%} cap)"
            )
        if limits["single_position_max_qty"] < target_qty and limits["total_equity"] > 0:
            limit_reasons.append(
                f"Single position: {limits['single_position_max_qty']} shares "
                f"({DEFAULT_LIMITS.MAX_SINGLE_POSITION:.0%} cap)"
            )
        limits_detail = "; ".join(limit_reasons) if limit_reasons else "No capacity available"
        return {
            "risk_assessment": RiskAssessment(
                verdict="REJECTED",
                reason=(
                    f"LIMIT EXCEEDED: Requested {target_qty} shares. "
                    f"Maximum allowed: {max_allowed} shares. [{limits_detail}]"
                ),
                approved_quantity=0,
                max_exposure_allowed=max_allowed * live_price,
                risk_score=6,
            )
        }

    total_equity = limits["total_equity"]
    sector_pct_current = limits["current_sector_value"] / total_equity if total_equity > 0 else 0.0
    sector_pct_post = (
        (limits["current_sector_value"] + target_qty * live_price) / total_equity
        if total_equity > 0
        else 0.0
    )
    position_pct_current = (
        limits["existing_position_value"] / total_equity if total_equity > 0 else 0.0
    )
    position_pct_post = (
        (limits["existing_position_value"] + target_qty * live_price) / total_equity
        if total_equity > 0
        else 0.0
    )

    final_cost = target_qty * live_price
    cash_after_trade = limits["cash_balance"] - final_cost
    cap_candidates = [limits["cash_available_for_trade"]]
    if total_equity > 0:
        cap_candidates.extend(
            [limits["sector_value_room"], limits["single_position_value_room"]]
        )
    allowable_capital = max(0.0, min(cap_candidates)) if cap_candidates else 0.0

    validation_msg = (
        f"APPROVED (Est. Price: ${live_price:.2f}, Total: ${final_cost:,.2f}, "
        f"Cash After: ${cash_after_trade:,.2f}, Sector: {sector_pct_post:.1%}, "
        f"Ticker: {position_pct_post:.1%})"
    )

    context = (
        f"REQUEST: Validate BUY Trade for {ticker}\n"
        f"MODE: {'MANUAL USER EXECUTION' if is_manual else 'AUTOMATED STRATEGY'}\n"
        f"PRICE: ${live_price:.2f}\n"
        f"QUANTITY: {target_qty}\n"
        f"TRADE_VALUE: ${final_cost:,.2f}\n"
        f"CASH_BALANCE: ${limits['cash_balance']:,.2f}\n"
        f"CASH_AFTER_TRADE: ${cash_after_trade:,.2f}\n"
        f"SECTOR: {limits['sector']} | CURRENT: {sector_pct_current:.1%} | "
        f"POST: {sector_pct_post:.1%}\n"
        f"POSITION: CURRENT: {position_pct_current:.1%} | POST: {position_pct_post:.1%}\n"
        f"*** VALIDATION RESULT: {validation_msg} ***"
    )

    cfg = settings or get_settings()
    model = (
        llm
        if llm is not None
        else get_llm(cfg, temperature=cfg.llm_temperature_analytical, budget=budget)
    )
    runnable = model.with_structured_output(RiskAssessment)
    response = runnable.invoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=context)]
    )

    if response.verdict == "APPROVED":
        response.approved_quantity = target_qty
    elif response.verdict == "MODIFIED":
        response.approved_quantity = max(0, min(response.approved_quantity, limits["max_qty"]))
    else:
        response.approved_quantity = 0
    response.max_exposure_allowed = allowable_capital

    return {"risk_assessment": response}
