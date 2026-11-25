"""FastAPI application exposing ChurnMonk analytics, ML, optimization, and GenAI."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from churnmonk import __version__
from churnmonk.api.schemas import (
    CopilotQueryRequest,
    HealthResponse,
    OptimizerRunRequest,
    RAGQueryRequest,
)
from churnmonk.api.service import ChurnMonkService
from churnmonk.config import AppConfig, get_config
from churnmonk.logging_config import setup_logging


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the ChurnMonk FastAPI application."""
    cfg = config or get_config()
    setup_logging(level=cfg.log_level)
    svc = ChurnMonkService(config=cfg)

    application = FastAPI(
        title="ChurnMonk Intelligence API",
        description=(
            "Subscription Retention & Profitability Intelligence Platform API: "
            "Executive Analytics, Calibrated Churn Prediction, CLV, Labeled Synthetic "
            "RCT Uplift, MILP Profitability Optimization, and Grounded GenAI."
        ),
        version=__version__,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            project_name=cfg.project_name,
            version=__version__,
            environment=cfg.environment,
            duckdb_ready=svc.db_path.exists(),
            rag_index_ready=svc.rag.index_path.exists(),
            llm_provider=svc.llm.provider,
            llm_live_credentials=svc.llm.has_live_credentials(),
        )

    @application.get("/api/v1/executive/overview", tags=["Analytics"])
    def executive_overview() -> dict[str, Any]:
        try:
            return svc.get_executive_overview()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/customers", tags=["Customers"])
    def list_customers(
        search: str | None = Query(default=None),
        risk_category: str | None = Query(default=None),
        intervention_code: str | None = Query(default=None),
        uplift_persona: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            rows = svc.list_customers(
                search=search,
                risk_category=risk_category,
                intervention_code=intervention_code,
                uplift_persona=uplift_persona,
                limit=limit,
            )
            return {"count": len(rows), "customers": rows}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/customers/{msno}", tags=["Customers"])
    def customer_detail(msno: str) -> dict[str, Any]:
        try:
            return svc.get_customer_detail(msno)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/campaigns/summary", tags=["Campaigns"])
    def campaigns_summary() -> dict[str, Any]:
        return svc.get_campaigns_summary()

    @application.get("/api/v1/campaigns/export", response_class=PlainTextResponse, tags=["Campaigns"])
    def campaigns_export(
        intervention_code: str | None = Query(default=None),
        targeted_only: bool = Query(default=True),
    ) -> PlainTextResponse:
        try:
            csv_text = svc.export_campaign_csv_text(
                intervention_code=intervention_code,
                targeted_only=targeted_only,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        fname = f"churnmonk_campaign_{intervention_code or 'all'}.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @application.post("/api/v1/optimizer/run", tags=["Optimizer"])
    def run_optimizer(req: OptimizerRunRequest) -> dict[str, Any]:
        try:
            return svc.run_interactive_optimizer(
                budget=req.budget,
                gross_margin=req.gross_margin,
                capacity_overrides=req.capacity_overrides,
                cost_overrides=req.cost_overrides,
                discount_overrides=req.discount_overrides,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/optimizer/logs", tags=["Optimizer"])
    def optimizer_logs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        logs = svc.get_decision_logs(limit=limit)
        return {"count": len(logs), "logs": logs}

    @application.get("/api/v1/experimentation/summary", tags=["Experimentation"])
    def experimentation_summary() -> dict[str, Any]:
        try:
            return svc.get_experimentation_summary()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/genai/brief/{msno}", tags=["GenAI"])
    def genai_customer_brief(msno: str) -> dict[str, Any]:
        try:
            return svc.brief_gen.generate_brief(msno).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/v1/genai/rag", tags=["GenAI"])
    def genai_rag(req: RAGQueryRequest) -> dict[str, Any]:
        return svc.rag.answer(question=req.question, top_k=req.top_k).model_dump()

    @application.post("/api/v1/genai/copilot", tags=["GenAI"])
    def genai_copilot(req: CopilotQueryRequest) -> dict[str, Any]:
        try:
            return svc.copilot.ask(question=req.question).model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/api/v1/genai/telemetry", tags=["GenAI"])
    def genai_telemetry(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return svc.get_genai_telemetry(limit=limit)

    return application


app = create_app()
