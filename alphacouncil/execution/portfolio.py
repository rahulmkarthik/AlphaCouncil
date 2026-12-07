"""Paper portfolio persistence service with atomic JSON writes and typed trade results."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from alphacouncil.config import get_settings
from alphacouncil.execution.limits import PriceLookup, compute_position_headroom
from alphacouncil.execution.risk_rules import DEFAULT_LIMITS

logger = logging.getLogger(__name__)


class Position(BaseModel):
    ticker: str
    quantity: int
    avg_price: float
    current_value: float = 0.0


class TradeRecord(BaseModel):
    timestamp: str
    ticker: str
    action: str  # "BUY" or "SELL"
    quantity: int
    price: float
    total_cost: float
    pnl: Optional[float] = None  # Only for SELL trades


class PortfolioState(BaseModel):
    cash_balance: float
    holdings: Dict[str, Position]
    trade_history: List[TradeRecord]
    last_updated: str


class TradeExecutionResult(BaseModel):
    """Structured result returned by PortfolioService.execute_trade_typed()."""

    status: Literal["FILLED", "REJECTED", "INVALID"]
    ticker: str
    action: str
    quantity: int = Field(ge=0)
    price: float
    total_value: float = Field(default=0.0, ge=0.0)
    realized_pnl: Optional[float] = None
    cash_after: float
    message: str


class PortfolioService:
    """Manages paper-trading balances, positions, and trade history on disk."""

    def __init__(
        self,
        data_dir: Optional[Union[Path, str]] = None,
        filename: Optional[str] = None,
        price_lookup: Optional[PriceLookup] = None,
    ) -> None:
        settings = get_settings()
        resolved_filename = filename or settings.portfolio_filename
        if data_dir is None:
            resolved_dir = settings.resolved_data_dir
        else:
            candidate = Path(data_dir)
            resolved_dir = (
                candidate if candidate.is_absolute() else settings.project_root / candidate
            )

        self._price_lookup = price_lookup
        self.file_path = str(resolved_dir / resolved_filename)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load_or_create()

        if not Path(self.file_path).exists():
            logger.info("Creating new portfolio ledger at %s", self.file_path)
            self.save()

    def _load_or_create(self) -> PortfolioState:
        """Load the portfolio from disk or create a fresh $100k account."""
        path = Path(self.file_path)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                return PortfolioState(**data)
            except Exception as exc:
                backup_path = path.with_suffix(
                    f".corrupt.{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
                )
                try:
                    shutil.copy2(path, backup_path)
                    logger.warning(
                        "Failed to load portfolio %s (%s); backed up to %s and starting fresh.",
                        path,
                        exc,
                        backup_path,
                    )
                except OSError:
                    logger.warning("Failed to load portfolio %s: %s. Starting fresh.", path, exc)

        return PortfolioState(
            cash_balance=100000.0,
            holdings={},
            trade_history=[],
            last_updated=datetime.now().isoformat(),
        )

    def save(self) -> None:
        """Atomically persist current state to JSON."""
        self.state.last_updated = datetime.now().isoformat()
        path = Path(self.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(self.state.model_dump_json(indent=2))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get_state(self) -> PortfolioState:
        return self.state

    def get_cash(self) -> float:
        return self.state.cash_balance

    def get_holding(self, ticker: str) -> Optional[Position]:
        return self.state.holdings.get(ticker.upper())

    def execute_trade_typed(
        self,
        ticker: str,
        action: str,
        qty: int,
        price: float,
    ) -> TradeExecutionResult:
        """Execute a BUY or SELL trade and return a typed TradeExecutionResult."""
        symbol = ticker.upper()
        verb = action.upper()

        if qty <= 0 or not math.isfinite(price) or price <= 0:
            return TradeExecutionResult(
                status="REJECTED",
                ticker=symbol,
                action=verb,
                quantity=0,
                price=0.0 if not math.isfinite(price) else price,
                cash_after=self.state.cash_balance,
                message="❌ REJECTED: Quantity and price must be positive.",
            )

        total_cost = qty * price

        if verb == "BUY":
            if self.state.cash_balance < total_cost:
                return TradeExecutionResult(
                    status="REJECTED",
                    ticker=symbol,
                    action=verb,
                    quantity=0,
                    price=price,
                    cash_after=self.state.cash_balance,
                    message=(
                        f"❌ REJECTED: Insufficient Cash "
                        f"(${self.state.cash_balance:.2f} < ${total_cost:.2f})"
                    ),
                )

            limits = compute_position_headroom(
                symbol, price, state=self.state, price_lookup=self._price_lookup
            )
            total_equity = limits.total_equity
            breaches = []

            if limits.cash_max_qty <= 0 or qty > limits.cash_max_qty:
                breaches.append(
                    f"cash buffer ${DEFAULT_LIMITS.MIN_CASH_BUFFER:,.0f} "
                    f"(deployable ${limits.cash_available_for_trade:,.2f})"
                )

            if total_equity > 0:
                projected_sector_pct = (
                    limits.current_sector_value + qty * price
                ) / total_equity
                if limits.sector_max_qty <= 0 or qty > limits.sector_max_qty:
                    breaches.append(
                        f"{limits.sector} sector {projected_sector_pct:.1%} "
                        f"(limit {limits.sector_limit_pct:.0%})"
                    )

                projected_position_pct = (
                    limits.existing_position_value + qty * price
                ) / total_equity
                if (
                    limits.single_position_max_qty <= 0
                    or qty > limits.single_position_max_qty
                ):
                    breaches.append(
                        f"{symbol} weight {projected_position_pct:.1%} "
                        f"(limit {DEFAULT_LIMITS.MAX_SINGLE_POSITION:.0%})"
                    )

            if breaches:
                headroom_note = f" max {limits.max_qty} shares"
                detail = "; ".join(breaches)
                return TradeExecutionResult(
                    status="REJECTED",
                    ticker=symbol,
                    action=verb,
                    quantity=0,
                    price=price,
                    cash_after=self.state.cash_balance,
                    message=(
                        f"❌ REJECTED: Risk limits exceeded — {detail}. Allowed{headroom_note}."
                    ),
                )

            self.state.cash_balance -= total_cost
            if symbol in self.state.holdings:
                pos = self.state.holdings[symbol]
                new_total_qty = pos.quantity + qty
                pos.avg_price = ((pos.quantity * pos.avg_price) + total_cost) / new_total_qty
                pos.quantity = new_total_qty
            else:
                self.state.holdings[symbol] = Position(
                    ticker=symbol, quantity=qty, avg_price=price
                )

            self._log_trade(symbol, "BUY", qty, price, total_cost)
            self.save()
            return TradeExecutionResult(
                status="FILLED",
                ticker=symbol,
                action="BUY",
                quantity=qty,
                price=price,
                total_value=total_cost,
                cash_after=self.state.cash_balance,
                message=f"✅ FILLED: Bought {qty} {symbol} @ ${price:.2f}",
            )

        if verb == "SELL":
            pos = self.state.holdings.get(symbol)
            if not pos or pos.quantity < qty:
                return TradeExecutionResult(
                    status="REJECTED",
                    ticker=symbol,
                    action="SELL",
                    quantity=0,
                    price=price,
                    cash_after=self.state.cash_balance,
                    message=(
                        f"❌ REJECTED: Insufficient Holdings "
                        f"({pos.quantity if pos else 0} < {qty})"
                    ),
                )

            self.state.cash_balance += total_cost
            cost_basis = qty * pos.avg_price
            realized_pnl = total_cost - cost_basis

            pos.quantity -= qty
            if pos.quantity == 0:
                del self.state.holdings[symbol]

            self._log_trade(symbol, "SELL", qty, price, total_cost, realized_pnl)
            self.save()
            return TradeExecutionResult(
                status="FILLED",
                ticker=symbol,
                action="SELL",
                quantity=qty,
                price=price,
                total_value=total_cost,
                realized_pnl=realized_pnl,
                cash_after=self.state.cash_balance,
                message=(
                    f"✅ FILLED: Sold {qty} {symbol} @ ${price:.2f} "
                    f"(P&L: ${realized_pnl:+.2f})"
                ),
            )

        return TradeExecutionResult(
            status="INVALID",
            ticker=symbol,
            action=verb,
            quantity=0,
            price=price,
            cash_after=self.state.cash_balance,
            message="❌ INVALID ACTION",
        )

    def execute_trade(self, ticker: str, action: str, qty: int, price: float) -> str:
        """Backward-compatible string-returning wrapper around execute_trade_typed()."""
        return self.execute_trade_typed(ticker, action, qty, price).message

    def _log_trade(
        self,
        ticker: str,
        action: str,
        qty: int,
        price: float,
        total: float,
        pnl: Optional[float] = None,
    ) -> None:
        record = TradeRecord(
            timestamp=datetime.now().isoformat(),
            ticker=ticker,
            action=action,
            quantity=qty,
            price=price,
            total_cost=total,
            pnl=pnl,
        )
        self.state.trade_history.append(record)
