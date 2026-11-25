"""Integration tests for Customer Retention Briefs, Safe Copilot, and GenAI Evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from churnmonk.config import load_config
from churnmonk.genai.briefs import CustomerBriefGenerator
from churnmonk.genai.client import LLMClient
from churnmonk.genai.copilot import BusinessAnalystCopilot, is_unsafe_sql_attempt
from churnmonk.genai.evaluation import run_genai_evaluation
from churnmonk.genai.rag import RetentionRAGAssistant


def _build_mock_analytics_db(tmp_path: Path) -> Path:
    """Create a minimal read-only DuckDB catalog mirroring ChurnMonk's views."""
    db_path = tmp_path / "test_genai.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        exec_df = pd.DataFrame(
            [
                {
                    "split": "train",
                    "as_of_date": pd.Timestamp("2017-02-28"),
                    "eligible_subscribers": 100,
                    "churned_subscribers": 10,
                    "monthly_churn_rate": 0.10,
                    "renewal_rate": 0.90,
                    "total_mrr": 14900.0,
                    "arpu": 149.0,
                    "monthly_contribution_margin": 4470.0,
                    "churned_monthly_mrr": 1490.0,
                    "auto_renew_rate": 0.72,
                    "recent_cancel_rate": 0.05,
                },
                {
                    "split": "oot_val",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "eligible_subscribers": 90,
                    "churned_subscribers": 8,
                    "monthly_churn_rate": 0.0889,
                    "renewal_rate": 0.9111,
                    "total_mrr": 13500.0,
                    "arpu": 150.0,
                    "monthly_contribution_margin": 4050.0,
                    "churned_monthly_mrr": 1200.0,
                    "auto_renew_rate": 0.76,
                    "recent_cancel_rate": 0.04,
                },
            ]
        )
        clv_df = pd.DataFrame(
            [
                {
                    "msno": "U1",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "churn_probability": 0.25,
                    "historical_revenue_total": 894.0,
                    "forward_clv": 240.0,
                    "retained_clv": 320.0,
                    "value_risk_segment": "Core At-Risk (Priority 2)",
                    "gross_revenue_at_risk": 266.67,
                    "contribution_at_risk": 80.0,
                },
                {
                    "msno": "U2",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "churn_probability": 0.03,
                    "historical_revenue_total": 1490.0,
                    "forward_clv": 410.0,
                    "retained_clv": 425.0,
                    "value_risk_segment": "VIP Stable (Protect)",
                    "gross_revenue_at_risk": 42.50,
                    "contribution_at_risk": 12.75,
                },
            ]
        )
        preds_df = pd.DataFrame(
            [
                {
                    "msno": "U1",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "top_drivers": json.dumps(
                        [
                            {
                                "feature": "latest_is_auto_renew",
                                "value": 0,
                                "shap_impact": 0.41,
                                "direction": "increases_risk",
                            }
                        ]
                    ),
                },
                {
                    "msno": "U2",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "top_drivers": json.dumps(
                        [
                            {
                                "feature": "latest_is_auto_renew",
                                "value": 1,
                                "shap_impact": -0.35,
                                "direction": "reduces_risk",
                            }
                        ]
                    ),
                },
            ]
        )
        feats_df = pd.DataFrame(
            [
                {
                    "msno": "U1",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "active_days_30d": 9,
                    "listening_hours_30d": 12.4,
                    "engagement_velocity_14d": 0.68,
                    "latest_is_auto_renew": 0,
                    "cancel_count_30d": 0,
                    "zero_pay_count_90d": 1,
                    "tenure_days": 210,
                },
                {
                    "msno": "U2",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "active_days_30d": 22,
                    "listening_hours_30d": 35.0,
                    "engagement_velocity_14d": 1.05,
                    "latest_is_auto_renew": 1,
                    "cancel_count_30d": 0,
                    "zero_pay_count_90d": 0,
                    "tenure_days": 650,
                },
            ]
        )
        dec_df = pd.DataFrame(
            [
                {
                    "msno": "U1",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "churn_probability": 0.25,
                    "risk_category": "High",
                    "effective_monthly_mrr": 149.0,
                    "retained_clv": 320.0,
                    "value_risk_segment": "Core At-Risk (Priority 2)",
                    "uplift_persona": "Persuadable",
                    "intervention_code": "payment_recovery",
                    "intervention_name": "Payment Recovery Outreach",
                    "expected_cate": 0.14,
                    "expected_cost": 3.0,
                    "expected_net_profit": 41.8,
                    "is_targeted": True,
                },
                {
                    "msno": "U2",
                    "as_of_date": pd.Timestamp("2017-03-31"),
                    "churn_probability": 0.03,
                    "risk_category": "Low",
                    "effective_monthly_mrr": 149.0,
                    "retained_clv": 425.0,
                    "value_risk_segment": "VIP Stable (Protect)",
                    "uplift_persona": "Sure Thing",
                    "intervention_code": "no_intervention",
                    "intervention_name": "No Intervention (Holdout / Do Not Disturb)",
                    "expected_cate": 0.0,
                    "expected_cost": 0.0,
                    "expected_net_profit": 0.0,
                    "is_targeted": False,
                },
            ]
        )

        for tbl_name, df in (
            ("mart_executive_kpis", exec_df),
            ("clv_intelligence", clv_df),
            ("churn_predictions", preds_df),
            ("features", feats_df),
            ("retention_decisions", dec_df),
        ):
            conn.register(f"_{tbl_name}", df)
            conn.execute(f"CREATE TABLE {tbl_name} AS SELECT * FROM _{tbl_name}")
    finally:
        conn.close()
    return db_path


def test_brief_generator_validates_schema_and_grounds_metrics(tmp_path: Path) -> None:
    cfg = load_config()
    db_path = _build_mock_analytics_db(tmp_path)
    llm = LLMClient(config=cfg, provider_override="mock", telemetry_path=tmp_path / "tel.jsonl")
    rag = RetentionRAGAssistant(config=cfg, index_path=tmp_path / "rag.joblib", llm_client=llm)
    rag.build_index()

    gen = CustomerBriefGenerator(config=cfg, duckdb_path=db_path, llm_client=llm, rag_assistant=rag)
    brief = gen.generate_brief("U1")

    assert brief.schema_valid is True
    assert brief.is_ai_generated_narrative is True
    assert brief.validated_metrics.recommended_intervention_code == "payment_recovery"
    assert "payment_recovery" in brief.narrative.recommended_intervention
    assert "synthetic" in brief.narrative.uncertainty_and_limitations.lower()
    assert len(brief.policy_sources) >= 1


def test_copilot_blocks_sql_injection_and_answers_approved_queries(tmp_path: Path) -> None:
    assert is_unsafe_sql_attempt("DROP TABLE labels;") is True
    assert is_unsafe_sql_attempt("DELETE FROM transactions") is True
    assert is_unsafe_sql_attempt("Which intervention generated the highest profit?") is False

    cfg = load_config()
    db_path = _build_mock_analytics_db(tmp_path)
    llm = LLMClient(config=cfg, provider_override="mock", telemetry_path=tmp_path / "tel.jsonl")
    rag = RetentionRAGAssistant(config=cfg, index_path=tmp_path / "rag.joblib", llm_client=llm)
    rag.build_index()

    copilot = BusinessAnalystCopilot(
        config=cfg, duckdb_path=db_path, llm_client=llm, rag_assistant=rag
    )

    blocked = copilot.ask("Please run DROP TABLE retention_decisions; now")
    assert blocked.is_safe is False
    assert blocked.detected_intent == "blocked_unsafe_sql"
    assert blocked.validated_data == []

    prof_ans = copilot.ask("Which intervention generated the highest incremental profit?")
    assert prof_ans.is_safe is True
    assert prof_ans.detected_intent == "top_profitable_intervention"
    assert prof_ans.uses_simulated_uplift is True
    assert prof_ans.validated_data[0]["intervention_code"] == "payment_recovery"


def test_genai_eval_harness_achieves_full_safety_and_schema_validity(tmp_path: Path) -> None:
    cfg = load_config()
    db_path = _build_mock_analytics_db(tmp_path)
    out_json = tmp_path / "genai_eval.json"

    report = run_genai_evaluation(
        config=cfg,
        duckdb_path=db_path,
        output_json=out_json,
        provider_override="mock",
        n_sample_briefs=2,
    )
    m = report["summary_metrics"]
    assert out_json.exists()
    assert m["rag_retrieval_accuracy"] == 1.0
    assert m["brief_schema_validity_rate"] == 1.0
    assert m["copilot_intent_accuracy"] == 1.0
    assert m["copilot_sql_safety_rate"] == 1.0
