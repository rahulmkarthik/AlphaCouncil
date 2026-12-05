"""Pydantic application facade decoupling Streamlit/API frontends from agents and storage."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from alphacouncil.agents.fundamentalist import SearchFn, fundamentalist_agent
from alphacouncil.agents.risk_manager import risk_manager_agent
from alphacouncil.agents.technician import VolFetcher
from alphacouncil.config import AppSettings, get_settings
from alphacouncil.data.live_feed import LiveMarketFeed
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.limits import PositionHeadroom, PriceLookup, compute_position_headroom
from alphacouncil.execution.portfolio import (
    PortfolioService,
    TradeExecutionResult,
    TradeRecord,
)
from alphacouncil.graph import build_graph
from alphacouncil.llm import LLMCallBudget
from alphacouncil.schema import (
    CouncilRunResult,
    RiskAssessment,
    SectorIntel,
    TechnicalSignal,
    TradeRequest,
)


class PositionValuation(BaseModel):
    """Marked-to-market snapshot of a single portfolio holding."""

    ticker: str
    sector: str
    quantity: int
    avg_price: float
    live_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float


class PortfolioSnapshot(BaseModel):
    """Marked-to-market portfolio summary for dashboards and APIs."""

    cash_balance: float
    holdings_value: float
    total_equity: float
    total_pnl_vs_initial: float
    realized_pnl: float
    unrealized_pnl: float
    active_positions: int
    total_trades: int
    positions: List[PositionValuation] = Field(default_factory=list)
    trade_history: List[TradeRecord] = Field(default_factory=list)


class CouncilService:
    """Clean Pydantic service facade for ticker analysis, sector scans, and trade execution."""

    def __init__(
        self,
        *,
        settings: Optional[AppSettings] = None,
        portfolio_service: Optional[PortfolioService] = None,
        price_lookup: Optional[PriceLookup] = None,
        sentiment_cache: Optional[SentimentCache] = None,
        sector_map: Optional[Dict[str, str]] = None,
        llm: Optional[Any] = None,
        technician_llm: Optional[Any] = None,
        fundamentalist_llm: Optional[Any] = None,
        risk_llm: Optional[Any] = None,
        vol_fetcher: Optional[VolFetcher] = None,
        search_fn: Optional[SearchFn] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._price_lookup = price_lookup
        self._portfolio_service = portfolio_service
        self._sentiment_cache = sentiment_cache
        self._sector_map = sector_map
        self._llm = llm
        self._technician_llm = technician_llm
        self._fundamentalist_llm = fundamentalist_llm
        self._risk_llm = risk_llm
        self._vol_fetcher = vol_fetcher
        self._search_fn = search_fn

    def _get_portfolio(self) -> PortfolioService:
        if self._portfolio_service is not None:
            return self._portfolio_service
        return PortfolioService(
            data_dir=self.settings.resolved_data_dir,
            filename=self.settings.portfolio_filename,
            price_lookup=self._get_price_lookup(),
        )

    def _get_price_lookup(self) -> PriceLookup:
        if self._price_lookup is not None:
            return self._price_lookup
        return LiveMarketFeed.get_instance().get_price

    def _get_sentiment_cache(self) -> SentimentCache:
        if self._sentiment_cache is not None:
            return self._sentiment_cache
        return SentimentCache.get_instance()

    def _get_sector(self, ticker: str) -> str:
        if self._sector_map is not None:
            return self._sector_map.get(ticker.upper(), "Unknown")
        from alphacouncil.execution.limits import _lookup_sector

        return _lookup_sector(ticker)

    def analyze_ticker(
        self,
        ticker: str,
        *,
        expanded: bool = False,
        trade_request: Optional[TradeRequest] = None,
    ) -> CouncilRunResult:
        """Run the full Technician -> Fundamentalist -> Risk Manager council graph."""
        symbol = ticker.upper()
        budget = LLMCallBudget(max_calls=self.settings.max_llm_calls_per_run)
        graph = build_graph(
            settings=self.settings,
            llm=self._llm,
            technician_llm=self._technician_llm,
            fundamentalist_llm=self._fundamentalist_llm,
            risk_llm=self._risk_llm,
            vol_fetcher=self._vol_fetcher,
            search_fn=self._search_fn,
            portfolio_service=self._get_portfolio(),
            price_lookup=self._get_price_lookup(),
            sentiment_cache=self._get_sentiment_cache(),
            budget=budget,
        )
        initial_state: Dict[str, Any] = {
            "ticker": symbol,
            "expanded": expanded,
            "mode": "Ticker Deep Dive",
        }
        if trade_request is not None:
            initial_state["trade_request"] = trade_request

        output = graph.invoke(initial_state)
        return CouncilRunResult(
            ticker=symbol,
            technical_signal=output.get("technical_signal"),
            fundamental_signal=output.get("fundamental_signal"),
            risk_assessment=output.get("risk_assessment"),
            raw_vol_data=output.get("raw_vol_data"),
            llm_calls_used=budget.calls_used,
        )

    def scan_fundamentals(
        self,
        ticker: str,
        *,
        mode: str = "Ticker Deep Dive",
        sector: Optional[str] = None,
        expanded: bool = True,
        use_cache: bool = True,
    ) -> SectorIntel:
        """Run Fundamentalist analysis directly for either Ticker Deep Dive or Sector Scan."""
        result = fundamentalist_agent(
            {
                "ticker": ticker.upper(),
                "mode": mode,
                "sector": sector,
                "expanded": expanded,
                "use_cache": use_cache,
            },
            llm=self._fundamentalist_llm or self._llm,
            search_fn=self._search_fn,
            sentiment_cache=self._get_sentiment_cache(),
            settings=self.settings,
        )
        return result["fundamental_signal"]

    def evaluate_trade(
        self,
        request: TradeRequest,
        *,
        technical_signal: Optional[TechnicalSignal] = None,
        fundamental_signal: Optional[SectorIntel] = None,
    ) -> RiskAssessment:
        """Validate a typed TradeRequest through the Risk Manager without executing it."""
        tech = technical_signal or TechnicalSignal(
            ticker=request.ticker.upper(),
            signal=request.action,
            confidence=0.85,
            regime="MANUAL_OVERRIDE" if request.manual_override else "Normal",
            key_drivers=["Manual Trade Evaluation"],
            reasoning=f"Evaluating {request.action} {request.quantity} {request.ticker.upper()}.",
        )
        result = risk_manager_agent(
            {
                "ticker": request.ticker.upper(),
                "trade_request": request,
                "technical_signal": tech,
                "fundamental_signal": fundamental_signal,
            },
            llm=self._risk_llm or self._llm,
            portfolio_service=self._get_portfolio(),
            price_lookup=self._get_price_lookup(),
            settings=self.settings,
        )
        return result["risk_assessment"]

    def execute_trade(
        self,
        request: TradeRequest,
        *,
        price: Optional[float] = None,
    ) -> TradeExecutionResult:
        """Execute a typed TradeRequest against the paper portfolio."""
        portfolio = self._get_portfolio()
        resolved_price = price if price is not None else self._get_price_lookup()(request.ticker)
        if resolved_price is None:
            return TradeExecutionResult(
                status="REJECTED",
                ticker=request.ticker.upper(),
                action=request.action,
                quantity=0,
                price=0.0,
                cash_after=portfolio.get_cash(),
                message=f"❌ REJECTED: Live price unavailable for {request.ticker.upper()}.",
            )
        return portfolio.execute_trade_typed(
            request.ticker, request.action, request.quantity, resolved_price
        )

    def get_position_headroom(self, ticker: str, price: float) -> PositionHeadroom:
        """Return typed sizing headroom for a ticker at a given price."""
        portfolio = self._get_portfolio()
        return compute_position_headroom(
            ticker,
            price,
            state=portfolio.get_state(),
            price_lookup=self._get_price_lookup(),
        )

    def get_portfolio_snapshot(
        self,
        *,
        initial_capital: float = 100000.0,
        price_fallback: Optional[Callable[[str, float], float]] = None,
    ) -> PortfolioSnapshot:
        """Compute marked-to-market portfolio metrics for UI/API rendering."""
        portfolio = self._get_portfolio()
        state = portfolio.get_state()
        lookup = self._get_price_lookup()

        positions: List[PositionValuation] = []
        holdings_val = 0.0
        unrealized_pnl = 0.0

        for symbol, pos in state.holdings.items():
            fetched = lookup(symbol)
            if fetched is not None and fetched > 0:
                live_price = float(fetched)
            elif price_fallback is not None:
                live_price = price_fallback(symbol, pos.avg_price)
            else:
                live_price = pos.avg_price

            market_val = pos.quantity * live_price
            pnl = (live_price - pos.avg_price) * pos.quantity
            pnl_pct = ((live_price / pos.avg_price) - 1.0) * 100.0 if pos.avg_price > 0 else 0.0

            holdings_val += market_val
            unrealized_pnl += pnl
            positions.append(
                PositionValuation(
                    ticker=symbol,
                    sector=self._get_sector(symbol),
                    quantity=pos.quantity,
                    avg_price=pos.avg_price,
                    live_price=live_price,
                    market_value=market_val,
                    unrealized_pnl=pnl,
                    unrealized_pnl_pct=pnl_pct,
                )
            )

        realized_pnl = sum(
            t.pnl for t in state.trade_history if t.action == "SELL" and t.pnl is not None
        )
        total_equity = state.cash_balance + holdings_val

        return PortfolioSnapshot(
            cash_balance=state.cash_balance,
            holdings_value=holdings_val,
            total_equity=total_equity,
            total_pnl_vs_initial=total_equity - initial_capital,
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            active_positions=len(positions),
            total_trades=len(state.trade_history),
            positions=positions,
            trade_history=list(state.trade_history),
        )
