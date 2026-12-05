"""Lazy LLM factory and per-run call budget enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from alphacouncil.config import AppSettings, get_settings


class LLMBudgetExceededError(RuntimeError):
    """Raised when an agent run exceeds its configured LLM invocation budget."""


@dataclass
class LLMCallBudget:
    """Tracks and caps LLM invocations within a single council run."""

    max_calls: int = 6
    calls_used: int = 0

    def consume(self, count: int = 1) -> None:
        if self.calls_used + count > self.max_calls:
            raise LLMBudgetExceededError(
                f"LLM call budget exceeded ({self.calls_used + count} > {self.max_calls})."
            )
        self.calls_used += count

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls_used)


class BudgetedLLM:
    """Thin proxy around a LangChain chat model that enforces an LLMCallBudget."""

    def __init__(self, inner: Any, budget: LLMCallBudget) -> None:
        self._inner = inner
        self._budget = budget

    def bind_tools(self, tools: Any, **kwargs: Any) -> "BudgetedLLM":
        return BudgetedLLM(self._inner.bind_tools(tools, **kwargs), self._budget)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "BudgetedLLM":
        return BudgetedLLM(self._inner.with_structured_output(schema, **kwargs), self._budget)

    def invoke(self, payload: Any, **kwargs: Any) -> Any:
        self._budget.consume(1)
        return self._inner.invoke(payload, **kwargs)


def get_llm(
    settings: Optional[AppSettings] = None,
    *,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    max_retries: Optional[int] = None,
    budget: Optional[LLMCallBudget] = None,
) -> Any:
    """Lazily instantiate a chat LLM using AppSettings without import-time side effects."""
    cfg = settings or get_settings()
    resolved_model = model or cfg.llm_model
    resolved_temp = (
        cfg.llm_temperature_analytical if temperature is None else temperature
    )
    resolved_retries = cfg.llm_max_retries if max_retries is None else max_retries

    if cfg.llm_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "temperature": resolved_temp,
            "max_retries": resolved_retries,
            "timeout": cfg.llm_timeout_seconds,
        }
        if cfg.google_api_key is not None:
            kwargs["google_api_key"] = cfg.google_api_key.get_secret_value()
        llm: Any = ChatGoogleGenerativeAI(**kwargs)
    elif cfg.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": resolved_model,
            "temperature": resolved_temp,
            "max_retries": resolved_retries,
            "timeout": cfg.llm_timeout_seconds,
        }
        if cfg.openai_api_key is not None:
            kwargs["api_key"] = cfg.openai_api_key.get_secret_value()
        llm = ChatOpenAI(**kwargs)
    else:
        raise ValueError(f"Unsupported LLM provider: {cfg.llm_provider!r}")

    if budget is not None:
        return BudgetedLLM(llm, budget)
    return llm
