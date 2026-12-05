"""Shared helpers and typed Pydantic models for portfolio exposure limits."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, Field
from volsense_inference.sector_mapping import get_sector_map  # type: ignore

from alphacouncil.config import get_settings
from alphacouncil.data.live_feed import LiveMarketFeed
from alphacouncil.execution.risk_rules import DEFAULT_LIMITS, RiskLimits

PriceLookup = Callable[[str], Optional[float]]


class PositionHeadroom(BaseModel):
    """Typed sizing capacity respecting cash buffer, sector, and single-name caps."""

    cash_balance: float
    cash_available_for_trade: float = Field(ge=0.0)
    cash_max_qty: int = Field(ge=0)
    sector: str
    sector_limit_pct: float = Field(ge=0.0, le=1.0)
    sector_value_room: float = Field(ge=0.0)
    sector_max_qty: int = Field(ge=0)
    current_sector_value: float = Field(ge=0.0)
    total_equity: float
    holdings_value: float = Field(ge=0.0)
    existing_position_value: float = Field(ge=0.0)
    single_position_limit_pct: float = Field(ge=0.0, le=1.0)
    single_position_value_room: float = Field(ge=0.0)
    single_position_max_qty: int = Field(ge=0)
    max_qty: int = Field(ge=0)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@lru_cache(maxsize=4)
def _get_sector_map(universe_version: str) -> Dict[str, str]:
    return get_sector_map(universe_version)


def _lookup_sector(ticker: str) -> str:
    sector_map = _get_sector_map(get_settings().volsense_universe_version)
    return sector_map.get(ticker.upper(), "Unknown")


def _portfolio_exposure_snapshot(state: Any, price_lookup: PriceLookup):
    sector_totals: Dict[str, float] = defaultdict(float)
    holdings_val = 0.0
    existing_values: Dict[str, float] = {}

    for symbol, pos in state.holdings.items():
        try:
            raw_price = price_lookup(symbol)
        except Exception:
            raw_price = None
        if raw_price is not None and math.isfinite(float(raw_price)) and float(raw_price) > 0:
            live_price = float(raw_price)
        else:
            live_price = pos.avg_price
        value = pos.quantity * live_price
        sector = _lookup_sector(symbol)
        sector_totals[sector] += value
        holdings_val += value
        existing_values[symbol.upper()] = value

    return holdings_val, sector_totals, existing_values


def compute_position_headroom(
    ticker: str,
    price: float,
    state: Any = None,
    price_lookup: Optional[PriceLookup] = None,
    limits_config: Optional[RiskLimits] = None,
) -> PositionHeadroom:
    """Return typed sizing capacity respecting cash buffer, sector, and single-name caps."""
    if state is None:
        from alphacouncil.execution.portfolio import PortfolioService

        state = PortfolioService().get_state()

    resolved_lookup = price_lookup or LiveMarketFeed.get_instance().get_price
    cfg = limits_config or DEFAULT_LIMITS

    symbol = ticker.upper()
    holdings_val, sector_totals, existing_values = _portfolio_exposure_snapshot(
        state, resolved_lookup
    )

    total_equity = state.cash_balance + holdings_val
    sector = _lookup_sector(symbol)
    sector_limit_pct = cfg.SECTOR_EXCEPTIONS.get(sector, cfg.MAX_SECTOR_EXPOSURE)
    current_sector_value = sector_totals[sector]
    existing_position_value = existing_values.get(symbol, 0.0)

    cash_balance = state.cash_balance
    cash_available = max(cash_balance - cfg.MIN_CASH_BUFFER, 0.0)

    if not math.isfinite(price) or price <= 0:
        cash_max_qty = 0
        sector_max_qty = 0
        single_max_qty = 0
        sector_value_room = 0.0
        single_value_room = 0.0
    else:
        cash_max_qty = int(cash_available / price)
        if total_equity > 0:
            sector_value_room = max(
                sector_limit_pct * total_equity - current_sector_value, 0.0
            )
            sector_max_qty = int(sector_value_room / price)
            single_value_room = max(
                cfg.MAX_SINGLE_POSITION * total_equity - existing_position_value,
                0.0,
            )
            single_max_qty = int(single_value_room / price)
        else:
            sector_value_room = 0.0
            single_value_room = 0.0
            sector_max_qty = int(cash_available / price)
            single_max_qty = int(cash_available / price)

    max_qty = max(0, min(cash_max_qty, sector_max_qty, single_max_qty))

    return PositionHeadroom(
        cash_balance=cash_balance,
        cash_available_for_trade=cash_available,
        cash_max_qty=max(cash_max_qty, 0),
        sector=sector,
        sector_limit_pct=sector_limit_pct,
        sector_value_room=sector_value_room,
        sector_max_qty=max(sector_max_qty, 0),
        current_sector_value=current_sector_value,
        total_equity=total_equity,
        holdings_value=holdings_val,
        existing_position_value=existing_position_value,
        single_position_limit_pct=cfg.MAX_SINGLE_POSITION,
        single_position_value_room=single_value_room,
        single_position_max_qty=max(single_max_qty, 0),
        max_qty=max_qty,
    )
