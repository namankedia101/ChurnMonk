"""Contract tests verifying the Streamlit API client against ChurnMonk FastAPI."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from churnmonk.api.main import create_app
from churnmonk.config import EnvSettings, load_config

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api_client import ChurnMonkAPIClient  # noqa: E402


class _TestClientTransport(httpx.BaseTransport):
    """Bridge httpx.Client requests directly into FastAPI's in-process TestClient."""

    def __init__(self, test_client: TestClient) -> None:
        self._tc = test_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.url.query:
            path = f"{path}?{request.url.query.decode('utf-8')}"
        resp = self._tc.request(
            method=request.method,
            url=path,
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
            request=request,
        )


def test_streamlit_api_client_roundtrip_across_all_screens() -> None:
    env = EnvSettings(llm_provider="mock", churnmonk_env="test")
    cfg = load_config(env_settings=env)
    tc = TestClient(create_app(config=cfg))
    client = ChurnMonkAPIClient(base_url="http://testserver", transport=_TestClientTransport(tc))

    assert client.health()["status"] == "ok"
    assert len(client.executive_overview()["executive_kpis"]) >= 2

    custs = client.list_customers(limit=3)["customers"]
    assert len(custs) == 3
    msno = custs[0]["msno"]
    assert client.customer_detail(msno)["profile"]["msno"] == msno
    assert client.customer_brief(msno)["schema_valid"] is True

    assert len(client.campaigns_summary()["catalog"]) == 8
    csv_text = client.export_campaign_csv(intervention_code="payment_recovery")
    assert csv_text.startswith("msno,as_of_date")

    opt = client.run_optimizer(budget=15000.0, gross_margin=0.30)
    assert opt["milp_summary"]["total_expected_cost"] <= 15000.01
    assert client.optimizer_logs(limit=5)["count"] >= 1

    assert client.experimentation_summary()["is_simulated_rct"] is True
    assert client.ask_rag("How is monthly churn rate calculated?")["is_grounded"] is True
    assert client.ask_copilot("How much budget was allocated to discounts?")["is_safe"] is True
    assert "provider" in client.genai_telemetry()
