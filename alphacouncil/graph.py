"""LangGraph workflow builder for the AlphaCouncil investment committee."""

from __future__ import annotations

from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from alphacouncil.agents.fundamentalist import SearchFn, fundamentalist_agent
from alphacouncil.agents.risk_manager import risk_manager_agent
from alphacouncil.agents.technician import VolFetcher, technician_agent
from alphacouncil.config import AppSettings
from alphacouncil.data.sentiment_cache import SentimentCache
from alphacouncil.execution.limits import PriceLookup
from alphacouncil.execution.portfolio import PortfolioService
from alphacouncil.llm import BudgetedLLM, LLMCallBudget
from alphacouncil.state import AgentState


def _wrap_budget(llm: Optional[Any], budget: Optional[LLMCallBudget]) -> Optional[Any]:
    if llm is None or budget is None:
        return llm
    if isinstance(llm, BudgetedLLM):
        return llm if llm._budget is budget else BudgetedLLM(llm._inner, budget)
    return BudgetedLLM(llm, budget)


def build_graph(
    *,
    settings: Optional[AppSettings] = None,
    llm: Optional[Any] = None,
    technician_llm: Optional[Any] = None,
    fundamentalist_llm: Optional[Any] = None,
    risk_llm: Optional[Any] = None,
    vol_fetcher: Optional[VolFetcher] = None,
    search_fn: Optional[SearchFn] = None,
    portfolio_service: Optional[PortfolioService] = None,
    price_lookup: Optional[PriceLookup] = None,
    sentiment_cache: Optional[SentimentCache] = None,
    budget: Optional[LLMCallBudget] = None,
) -> Any:
    """Compile a linear Technician -> Fundamentalist -> Risk Manager LangGraph."""
    tech_model = _wrap_budget(technician_llm if technician_llm is not None else llm, budget)
    fund_model = _wrap_budget(fundamentalist_llm if fundamentalist_llm is not None else llm, budget)
    risk_model = _wrap_budget(risk_llm if risk_llm is not None else llm, budget)

    def _tech_node(state: AgentState) -> dict[str, Any]:
        return technician_agent(
            dict(state),
            llm=tech_model,
            vol_fetcher=vol_fetcher,
            settings=settings,
            budget=budget,
        )

    def _fund_node(state: AgentState) -> dict[str, Any]:
        return fundamentalist_agent(
            dict(state),
            llm=fund_model,
            search_fn=search_fn,
            sentiment_cache=sentiment_cache,
            settings=settings,
            budget=budget,
        )

    def _risk_node(state: AgentState) -> dict[str, Any]:
        return risk_manager_agent(
            dict(state),
            llm=risk_model,
            portfolio_service=portfolio_service,
            price_lookup=price_lookup,
            settings=settings,
            budget=budget,
        )

    workflow = StateGraph(AgentState)
    workflow.add_node("technician", _tech_node)
    workflow.add_node("fundamentalist", _fund_node)
    workflow.add_node("risk_manager", _risk_node)

    workflow.add_edge(START, "technician")
    workflow.add_edge("technician", "fundamentalist")
    workflow.add_edge("fundamentalist", "risk_manager")
    workflow.add_edge("risk_manager", END)

    return workflow.compile()


# Default compiled graph (zero import-time LLM/network side effects).
app = build_graph()
