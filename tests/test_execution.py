"""Deterministic unit tests for risk rules, position headroom, and paper portfolio execution."""

from __future__ import annotations

import math
from typing import Callable, Optional

import pytest
from pydantic import ValidationError

from alphacouncil.execution.limits import PositionHeadroom, compute_position_headroom
from alphacouncil.execution.portfolio import PortfolioService, PortfolioState, Position
from alphacouncil.execution.risk_rules import RiskLimits


class TestRiskLimitsModel:
    def test_validates_bounds(self) -> None:
        limits = RiskLimits(
            MAX_SECTOR_EXPOSURE=0.25,
            MAX_SINGLE_POSITION=0.08,
            MIN_CASH_BUFFER=5000.0,
            MAX_DAILY_DRAWDOWN=0.03,
        )
        assert limits.MAX_SECTOR_EXPOSURE == pytest.approx(0.25)

    def test_rejects_out_of_range_limits(self) -> None:
        with pytest.raises(ValidationError):
            RiskLimits(MAX_SINGLE_POSITION=1.5)
        with pytest.raises(ValidationError):
            RiskLimits(MIN_CASH_BUFFER=-100.0)


class TestPositionHeadroomModel:
    def test_returns_typed_model_with_dict_compat(
        self,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        state = PortfolioState(
            cash_balance=100000.0,
            holdings={},
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        hr = compute_position_headroom("NVDA", 120.0, state=state, price_lookup=mock_price_lookup)
        assert isinstance(hr, PositionHeadroom)
        assert hr.max_qty == 83
        assert hr["max_qty"] == 83
        assert hr.get("sector") == hr.sector

    def test_enforces_sector_cap_across_multiple_holdings(
        self,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        # Hold $25k of Technology (AAPL + MSFT) out of $100k equity -> only $5k Tech room left.
        state = PortfolioState(
            cash_balance=75000.0,
            holdings={
                "AAPL": Position(ticker="AAPL", quantity=75, avg_price=200.0),  # $15,000
                "MSFT": Position(ticker="MSFT", quantity=25, avg_price=400.0),  # $10,000
            },
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        hr = compute_position_headroom("NVDA", 120.0, state=state, price_lookup=mock_price_lookup)
        assert hr.total_equity == pytest.approx(100000.0)
        assert hr.sector_value_room == pytest.approx(5000.0)
        # int(5000 / 120) = 41 shares (tighter than 10% single-position cap of 83 shares).
        assert hr.sector_max_qty == 41
        assert hr.max_qty == 41

    def test_enforces_cash_buffer(
        self,
        mock_price_lookup: Callable[[str], Optional[float]],
    ) -> None:
        # Cash is $12,000 -> after $10,000 buffer, only $2,000 deployable.
        state = PortfolioState(
            cash_balance=12000.0,
            holdings={"SPY": Position(ticker="SPY", quantity=176, avg_price=500.0)},  # $88,000
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        hr = compute_position_headroom("NVDA", 120.0, state=state, price_lookup=mock_price_lookup)
        assert hr.cash_available_for_trade == pytest.approx(2000.0)
        assert hr.cash_max_qty == 16
        assert hr.max_qty == 16


class TestPortfolioTypedExecution:
    def test_weighted_average_cost_and_full_liquidation(
        self,
        isolated_portfolio: PortfolioService,
    ) -> None:
        r1 = isolated_portfolio.execute_trade_typed("NVDA", "BUY", 20, 100.0)
        assert r1.status == "FILLED"
        assert r1.total_value == pytest.approx(2000.0)

        r2 = isolated_portfolio.execute_trade_typed("NVDA", "BUY", 20, 120.0)
        assert r2.status == "FILLED"
        pos = isolated_portfolio.get_holding("NVDA")
        assert pos is not None
        assert pos.quantity == 40
        assert pos.avg_price == pytest.approx(110.0)

        # Liquidate entire position at $130 -> P&L = 40 * ($130 - $110) = +$800.
        r3 = isolated_portfolio.execute_trade_typed("NVDA", "SELL", 40, 130.0)
        assert r3.status == "FILLED"
        assert r3.realized_pnl == pytest.approx(800.0)
        assert isolated_portfolio.get_holding("NVDA") is None
        assert isolated_portfolio.get_cash() == pytest.approx(100800.0)

    def test_rejects_invalid_qty_price_and_action(
        self,
        isolated_portfolio: PortfolioService,
    ) -> None:
        assert isolated_portfolio.execute_trade_typed("NVDA", "BUY", 0, 120.0).status == "REJECTED"
        assert isolated_portfolio.execute_trade_typed("NVDA", "BUY", 5, -10.0).status == "REJECTED"
        assert (
            isolated_portfolio.execute_trade_typed("NVDA", "BUY", 5, math.nan).status == "REJECTED"
        )
        assert isolated_portfolio.execute_trade_typed("NVDA", "HOLD", 5, 120.0).status == "INVALID"

    def test_nan_holding_price_falls_back_to_avg_price(self) -> None:
        state = PortfolioState(
            cash_balance=90000.0,
            holdings={"AAPL": Position(ticker="AAPL", quantity=50, avg_price=200.0)},
            trade_history=[],
            last_updated="2026-01-01T00:00:00",
        )
        hr = compute_position_headroom(
            "NVDA",
            120.0,
            state=state,
            price_lookup=lambda ticker: math.nan,
        )
        assert hr.total_equity == pytest.approx(100000.0)
        assert hr.holdings_value == pytest.approx(10000.0)
