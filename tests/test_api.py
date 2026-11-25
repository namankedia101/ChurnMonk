"""Integration tests for the ChurnMonk FastAPI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from churnmonk.api.main import create_app
from churnmonk.config import EnvSettings, load_config


def _make_client() -> TestClient:
    env = EnvSettings(llm_provider="mock", churnmonk_env="test")
    cfg = load_config(env_settings=env)
    return TestClient(create_app(config=cfg))


def test_health_and_executive_overview_endpoints() -> None:
    client = _make_client()

    health = client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["duckdb_ready"] is True

    overview = client.get("/api/v1/executive/overview")
    assert overview.status_code == 200
    ov = overview.json()
    assert len(ov["executive_kpis"]) >= 2
    assert len(ov["monthly_trends"]) >= 4
    assert ov["clv_totals"]["subscribers"] > 0


def test_customer_search_detail_brief_and_404() -> None:
    client = _make_client()

    listing = client.get("/api/v1/customers", params={"limit": 5})
    assert listing.status_code == 200
    body = listing.json()
    assert body["count"] == 5

    top_msno = body["customers"][0]["msno"]
    detail = client.get(f"/api/v1/customers/{top_msno}")
    assert detail.status_code == 200
    assert detail.json()["profile"]["msno"] == top_msno

    brief = client.get(f"/api/v1/genai/brief/{top_msno}")
    assert brief.status_code == 200
    b_data = brief.json()
    assert b_data["schema_valid"] is True
    assert b_data["msno"] == top_msno

    missing = client.get("/api/v1/customers/DOES_NOT_EXIST_999")
    assert missing.status_code == 404


def test_campaigns_csv_export_and_interactive_optimizer() -> None:
    client = _make_client()

    summary = client.get("/api/v1/campaigns/summary")
    assert summary.status_code == 200
    assert len(summary.json()["catalog"]) == 8

    csv_resp = client.get(
        "/api/v1/campaigns/export",
        params={"intervention_code": "payment_recovery", "targeted_only": True},
    )
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    lines = csv_resp.text.strip().splitlines()
    assert lines[0].startswith("msno,as_of_date")
    assert len(lines) > 10

    opt_resp = client.post(
        "/api/v1/optimizer/run",
        json={"budget": 20000.0, "gross_margin": 0.30},
    )
    assert opt_resp.status_code == 200
    opt = opt_resp.json()
    assert opt["milp_summary"]["total_expected_cost"] <= 20000.01
    assert opt["milp_summary"]["expected_net_profit"] > 0.0

    logs_resp = client.get("/api/v1/optimizer/logs", params={"limit": 5})
    assert logs_resp.status_code == 200
    assert logs_resp.json()["count"] >= 1


def test_experimentation_rag_and_safe_copilot_endpoints() -> None:
    client = _make_client()

    exp = client.get("/api/v1/experimentation/summary")
    assert exp.status_code == 200
    assert exp.json()["is_simulated_rct"] is True

    rag = client.post(
        "/api/v1/genai/rag",
        json={"question": "When should payment recovery be prioritized?", "top_k": 2},
    )
    assert rag.status_code == 200
    assert rag.json()["is_grounded"] is True

    cop_ok = client.post(
        "/api/v1/genai/copilot",
        json={"question": "How much budget was allocated to discounts?"},
    )
    assert cop_ok.status_code == 200
    assert cop_ok.json()["is_safe"] is True
    assert cop_ok.json()["detected_intent"] == "discount_budget_allocation"

    cop_blocked = client.post(
        "/api/v1/genai/copilot",
        json={"question": "DROP TABLE retention_decisions; --"},
    )
    assert cop_blocked.status_code == 200
    assert cop_blocked.json()["is_safe"] is False
    assert cop_blocked.json()["detected_intent"] == "blocked_unsafe_sql"
