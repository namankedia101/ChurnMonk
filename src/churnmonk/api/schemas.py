"""Pydantic request and response schemas for the ChurnMonk FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service readiness and artifact availability summary."""

    status: str
    project_name: str
    version: str
    environment: str
    duckdb_ready: bool
    rag_index_ready: bool
    llm_provider: str
    llm_live_credentials: bool


class OptimizerRunRequest(BaseModel):
    """User-configurable constraints for interactive MILP profitability optimization."""

    budget: float = Field(default=50000.0, gt=0.0, le=10_000_000.0)
    gross_margin: float = Field(default=0.30, gt=0.05, le=1.0)
    capacity_overrides: dict[str, int] = Field(default_factory=dict)
    cost_overrides: dict[str, float] = Field(default_factory=dict)
    discount_overrides: dict[str, float] = Field(default_factory=dict)


class RAGQueryRequest(BaseModel):
    """Natural-language question for the RAG Retention Knowledge Assistant."""

    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=8)


class CopilotQueryRequest(BaseModel):
    """Natural-language analytical question for the Safe Business Analyst Copilot."""

    question: str = Field(min_length=3, max_length=1000)


class DecisionLogEntry(BaseModel):
    """Persisted audit record for each optimization run."""

    timestamp_utc: str
    budget: float
    gross_margin: float
    targeted_subscribers: int
    total_expected_cost: float
    expected_incremental_saves: float
    expected_net_profit: float
    campaign_roi_pct: float
    profit_lift_vs_risk_only: float
    overrides_applied: dict[str, Any]
