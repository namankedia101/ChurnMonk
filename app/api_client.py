"""Typed HTTP client used by the Streamlit BI app to consume ChurnMonk FastAPI."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIError(RuntimeError):
    """Raised when the ChurnMonk FastAPI backend is unreachable or returns an error."""


class ChurnMonkAPIClient:
    """Thin HTTP wrapper around ChurnMonk's FastAPI endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = base_url or os.getenv("CHURNMONK_API_URL", "http://127.0.0.1:8000")
        self.base_url = resolved_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        expect_text: bool = False,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.request(method, url, params=params, json=json_body)
                resp.raise_for_status()
                return resp.text if expect_text else resp.json()
        except httpx.ConnectError as exc:
            raise APIError(
                f"Cannot connect to ChurnMonk API at {self.base_url}. "
                "Start the backend with: uvicorn churnmonk.api.main:app --reload"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            raise APIError(f"API error {exc.response.status_code} on {path}: {detail}") from exc
        except httpx.HTTPError as exc:
            raise APIError(f"HTTP request failed on {path}: {exc}") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def executive_overview(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/executive/overview")

    def list_customers(
        self,
        search: str | None = None,
        risk_category: str | None = None,
        intervention_code: str | None = None,
        uplift_persona: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if search:
            params["search"] = search
        if risk_category and risk_category != "All":
            params["risk_category"] = risk_category
        if intervention_code and intervention_code != "All":
            params["intervention_code"] = intervention_code
        if uplift_persona and uplift_persona != "All":
            params["uplift_persona"] = uplift_persona
        return self._request("GET", "/api/v1/customers", params=params)

    def customer_detail(self, msno: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/customers/{msno}")

    def customer_brief(self, msno: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/genai/brief/{msno}")

    def campaigns_summary(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/campaigns/summary")

    def export_campaign_csv(
        self,
        intervention_code: str | None = None,
        targeted_only: bool = True,
    ) -> str:
        params: dict[str, Any] = {"targeted_only": targeted_only}
        if intervention_code and intervention_code != "All":
            params["intervention_code"] = intervention_code
        return self._request("GET", "/api/v1/campaigns/export", params=params, expect_text=True)

    def run_optimizer(
        self,
        budget: float,
        gross_margin: float,
        capacity_overrides: dict[str, int] | None = None,
        cost_overrides: dict[str, float] | None = None,
        discount_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "budget": float(budget),
            "gross_margin": float(gross_margin),
            "capacity_overrides": capacity_overrides or {},
            "cost_overrides": cost_overrides or {},
            "discount_overrides": discount_overrides or {},
        }
        return self._request("POST", "/api/v1/optimizer/run", json_body=payload)

    def optimizer_logs(self, limit: int = 20) -> dict[str, Any]:
        return self._request("GET", "/api/v1/optimizer/logs", params={"limit": limit})

    def experimentation_summary(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/experimentation/summary")

    def ask_rag(self, question: str, top_k: int = 3) -> dict[str, Any]:
        return self._request(
            "POST", "/api/v1/genai/rag", json_body={"question": question, "top_k": top_k}
        )

    def ask_copilot(self, question: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/genai/copilot", json_body={"question": question})

    def genai_telemetry(self, limit: int = 30) -> dict[str, Any]:
        return self._request("GET", "/api/v1/genai/telemetry", params={"limit": limit})
