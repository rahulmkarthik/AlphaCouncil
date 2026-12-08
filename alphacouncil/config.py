"""Centralized application settings and path resolution via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Runtime configuration for AlphaCouncil services, paths, and LLM budgets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ALPHACOUNCIL_",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Paths ---
    project_root: Path = Field(default=_DEFAULT_PROJECT_ROOT)
    data_dir: Optional[Path] = Field(default=None)
    logs_dir: Optional[Path] = Field(default=None)
    volsense_checkpoints_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices(
            "ALPHACOUNCIL_VOLSENSE_CHECKPOINTS_DIR",
            "VOLSENSE_MODELS_DIR",
        ),
    )
    portfolio_filename: str = Field(default="paper_portfolio.json")
    market_cache_filename: str = Field(default="market_cache.csv")
    sentiment_cache_filename: Optional[str] = Field(default=None)

    # --- LLM Configuration ---
    llm_provider: Literal["google", "openai"] = Field(default="google")
    llm_model: str = Field(default="gemini-2.5-flash")
    llm_temperature_analytical: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_temperature_research: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)

    # --- API & Cost Guardrails ---
    max_llm_calls_per_run: int = Field(default=6, ge=1, le=50)
    max_news_results_expanded: int = Field(default=10, ge=1, le=25)
    max_news_results_restricted: int = Field(default=5, ge=1, le=15)
    sentiment_cache_ttl_minutes: int = Field(default=90, ge=1)
    market_cache_ttl_hours: int = Field(default=24, ge=1)

    # --- VolSense Engine ---
    volsense_model_version: str = Field(default="volnetx")
    volsense_universe_version: str = Field(default="v507")
    volsense_history_start: str = Field(default="2015-01-01")
    volsense_lookback_days: int = Field(default=240, ge=65)

    # --- Credentials (accepts both ALPHACOUNCIL_* and standard unprefixed env vars) ---
    google_api_key: Optional[SecretStr] = Field(
        default=None,
        validation_alias=AliasChoices("ALPHACOUNCIL_GOOGLE_API_KEY", "GOOGLE_API_KEY"),
    )
    tavily_api_key: Optional[SecretStr] = Field(
        default=None,
        validation_alias=AliasChoices("ALPHACOUNCIL_TAVILY_API_KEY", "TAVILY_API_KEY"),
    )
    openai_api_key: Optional[SecretStr] = Field(
        default=None,
        validation_alias=AliasChoices("ALPHACOUNCIL_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir is not None else self.project_root / "data"

    @property
    def resolved_logs_dir(self) -> Path:
        return self.logs_dir if self.logs_dir is not None else self.project_root / "logs"

    @property
    def resolved_volsense_checkpoints_dir(self) -> Path:
        if self.volsense_checkpoints_dir is not None:
            return self.volsense_checkpoints_dir
        return self.project_root / "models" / "volsense"

    @property
    def portfolio_path(self) -> Path:
        return self.resolved_data_dir / self.portfolio_filename

    @property
    def market_cache_path(self) -> Path:
        return self.resolved_data_dir / self.market_cache_filename

    @property
    def sentiment_cache_path(self) -> Optional[Path]:
        if not self.sentiment_cache_filename:
            return None
        return self.resolved_data_dir / self.sentiment_cache_filename


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return the cached process-wide AppSettings instance."""
    return AppSettings()


def reset_settings_cache() -> None:
    """Clear the cached AppSettings instance (primarily for tests)."""
    get_settings.cache_clear()
