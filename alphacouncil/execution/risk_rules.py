"""Portfolio risk limit configuration validated via Pydantic v2."""

from __future__ import annotations

from typing import Dict

from pydantic import BaseModel, Field


class RiskLimits(BaseModel):
    """Hard portfolio risk constraints enforced across execution and risk agents."""

    MAX_SECTOR_EXPOSURE: float = Field(default=0.30, gt=0.0, le=1.0)
    MAX_SINGLE_POSITION: float = Field(default=0.10, gt=0.0, le=1.0)
    MIN_CASH_BUFFER: float = Field(default=10000.0, ge=0.0)
    MAX_DAILY_DRAWDOWN: float = Field(default=0.02, gt=0.0, le=1.0)
    SECTOR_EXCEPTIONS: Dict[str, float] = Field(
        default_factory=lambda: {"Index/ETF": 0.50}
    )


DEFAULT_LIMITS = RiskLimits()
