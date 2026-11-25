"""Read-only analytical repository and orchestration service for ChurnMonk API."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.genai.briefs import CustomerBriefGenerator
from churnmonk.genai.client import LLMClient
from churnmonk.genai.copilot import BusinessAnalystCopilot
from churnmonk.genai.rag import RetentionRAGAssistant
from churnmonk.optimization.interventions import load_intervention_catalog
from churnmonk.optimization.optimizer import optimize_retention_portfolio

logger = logging.getLogger("churnmonk.api.service")


class ChurnMonkService:
    """Stateless-friendly backend facade coordinating DuckDB, MILP, and GenAI."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.cfg = config or get_config()
        self.db_path = self.cfg.paths.duckdb_path.resolve()
        self.artifacts_dir = self.cfg.paths.artifacts_dir.resolve()
        self.processed_dir = self.cfg.paths.processed_data_dir.resolve()
        self.decision_log_path = self.artifacts_dir / "decision_logs.jsonl"

        self.llm = LLMClient(config=self.cfg)
        self.rag = RetentionRAGAssistant(config=self.cfg, llm_client=self.llm)
        self.brief_gen = CustomerBriefGenerator(
            config=self.cfg,
            duckdb_path=self.db_path,
            llm_client=self.llm,
            rag_assistant=self.rag,
        )
        self.copilot = BusinessAnalystCopilot(
            config=self.cfg,
            duckdb_path=self.db_path,
            llm_client=self.llm,
            rag_assistant=self.rag,
        )
        self._optimizer_base_df: pd.DataFrame | None = None

    def _query_df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB catalog missing at {self.db_path}. Run the data pipeline first."
            )
        with duckdb_session(db_path=self.db_path, config=self.cfg, read_only=True) as conn:
            if params:
                return conn.execute(sql, params).df()
            return conn.execute(sql).df()

    @staticmethod
    def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
        if df.empty:
            return []
        return json.loads(df.to_json(orient="records", date_format="iso"))

    def _read_artifact_json(self, filename: str) -> dict[str, Any]:
        path = self.artifacts_dir / filename
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Screen 1: Executive Overview
    # ------------------------------------------------------------------
    def get_executive_overview(self) -> dict[str, Any]:
        exec_kpis = self._df_to_records(
            self._query_df("SELECT * FROM mart_executive_kpis ORDER BY as_of_date")
        )
        monthly_trends = self._df_to_records(
            self._query_df("SELECT * FROM mart_monthly_trends ORDER BY billing_month")
        )
        cohort_retention = self._df_to_records(
            self._query_df(
                """
                SELECT * FROM mart_cohort_retention
                WHERE split = 'oot_val'
                ORDER BY tenure_band
                """
            )
        )
        segments = self._df_to_records(
            self._query_df(
                """
                SELECT * FROM mart_subscriber_segments
                WHERE split = 'oot_val'
                ORDER BY churn_rate DESC
                """
            )
        )
        clv_summary = self._read_artifact_json("clv_summary.json")
        opt_summary = self._read_artifact_json("optimization_summary.json")
        churn_eval = self._read_artifact_json("churn_evaluation.json")

        risk_counts = self._df_to_records(
            self._query_df(
                """
                SELECT
                    risk_category,
                    COUNT(*) AS subscribers,
                    ROUND(AVG(churn_probability), 4) AS avg_churn_prob,
                    ROUND(SUM(contribution_at_risk), 2) AS total_contribution_at_risk
                FROM clv_intelligence
                GROUP BY risk_category
                """
            )
        )

        return {
            "currency": self.cfg.economics.currency,
            "gross_margin": self.cfg.economics.gross_margin,
            "executive_kpis": exec_kpis,
            "monthly_trends": monthly_trends,
            "cohort_retention": cohort_retention,
            "lifecycle_segments": segments,
            "risk_distribution": risk_counts,
            "clv_totals": clv_summary.get("portfolio_totals", {}),
            "value_risk_matrix": clv_summary.get("value_risk_matrix", []),
            "optimization_headline": opt_summary.get("milp_summary", {}),
            "profit_lift_vs_risk_only": opt_summary.get("profit_lift_vs_risk_only_discount", 0.0),
            "champion_churn_model": churn_eval.get("champion_model", "unknown"),
            "is_simulated_uplift_opportunity": True,
        }

    # ------------------------------------------------------------------
    # Screen 2: Customer Intelligence
    # ------------------------------------------------------------------
    def list_customers(
        self,
        search: str | None = None,
        risk_category: str | None = None,
        intervention_code: str | None = None,
        uplift_persona: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = ["1 = 1"]
        params: list[Any] = []

        if search:
            clauses.append("LOWER(rd.msno) LIKE LOWER(?)")
            params.append(f"%{search.strip()}%")
        if risk_category and risk_category != "All":
            clauses.append("rd.risk_category = ?")
            params.append(risk_category)
        if intervention_code and intervention_code != "All":
            clauses.append("rd.intervention_code = ?")
            params.append(intervention_code)
        if uplift_persona and uplift_persona != "All":
            clauses.append("rd.uplift_persona = ?")
            params.append(uplift_persona)

        where_sql = " AND ".join(clauses)
        safe_limit = max(1, min(int(limit), 500))
        sql = f"""
        SELECT
            rd.msno,
            CAST(rd.as_of_date AS VARCHAR) AS as_of_date,
            rd.churn_probability,
            rd.risk_category,
            rd.effective_monthly_mrr,
            clv.forward_clv,
            rd.retained_clv,
            rd.value_risk_segment,
            rd.uplift_persona,
            rd.intervention_code,
            rd.intervention_name,
            rd.expected_cate,
            rd.expected_cost,
            rd.expected_net_profit,
            rd.is_targeted
        FROM retention_decisions rd
        INNER JOIN clv_intelligence clv
            ON rd.msno = clv.msno AND rd.as_of_date = clv.as_of_date
        WHERE {where_sql}
        ORDER BY rd.expected_net_profit DESC, rd.churn_probability DESC
        LIMIT {safe_limit}
        """
        return self._df_to_records(self._query_df(sql, params=params))

    def get_customer_detail(self, msno: str) -> dict[str, Any]:
        profile = self.brief_gen.generate_brief.__self__  # verify service initialized
        _ = profile
        from churnmonk.genai.briefs import fetch_subscriber_profile

        metrics = fetch_subscriber_profile(msno=msno, duckdb_path=self.db_path, config=self.cfg)

        # Fetch additional behavioral trend snapshot for Screen 2 charts
        trend_df = self._query_df(
            """
            SELECT
                active_days_7d,
                active_days_14d,
                active_days_30d,
                active_days_60d,
                listening_hours_7d,
                listening_hours_14d,
                listening_hours_30d,
                total_plays_30d,
                unique_songs_30d,
                avg_completion_rate_30d,
                skip_rate_30d,
                days_since_last_listen,
                txn_count_90d,
                discount_rate_90d,
                auto_renew_rate_90d
            FROM features
            WHERE msno = ? AND split = 'oot_val'
            LIMIT 1
            """,
            params=[msno],
        )
        uplift_df = self._query_df(
            """
            SELECT
                cate_price_incentive,
                cate_engagement_nudge,
                cate_billing_recovery,
                best_archetype,
                uplift_model
            FROM uplift_scores
            WHERE msno = ?
            LIMIT 1
            """,
            params=[msno],
        )

        return {
            "profile": metrics.model_dump(),
            "behavioral_snapshot": self._df_to_records(trend_df)[0] if not trend_df.empty else {},
            "uplift_breakdown": self._df_to_records(uplift_df)[0] if not uplift_df.empty else {},
            "currency": self.cfg.economics.currency,
        }

    # ------------------------------------------------------------------
    # Screen 3: Retention Campaigns & CSV Export
    # ------------------------------------------------------------------
    def get_campaigns_summary(self) -> dict[str, Any]:
        opt = self._read_artifact_json("optimization_summary.json")
        catalog = load_intervention_catalog(config=self.cfg)
        return {
            "currency": self.cfg.economics.currency,
            "simulation_disclosure": opt.get("simulation_disclosure", ""),
            "milp_summary": opt.get("milp_summary", {}),
            "intervention_breakdown": opt.get("intervention_breakdown", []),
            "catalog": [spec.model_dump() for spec in catalog.interventions],
        }

    def export_campaign_csv_text(
        self,
        intervention_code: str | None = None,
        targeted_only: bool = True,
    ) -> str:
        clauses: list[str] = ["1 = 1"]
        params: list[Any] = []
        if targeted_only:
            clauses.append("is_targeted = TRUE")
        if intervention_code and intervention_code != "All":
            clauses.append("intervention_code = ?")
            params.append(intervention_code)

        sql = f"""
        SELECT
            msno,
            CAST(as_of_date AS VARCHAR) AS as_of_date,
            churn_probability,
            risk_category,
            effective_monthly_mrr,
            retained_clv,
            uplift_persona,
            intervention_code,
            intervention_name,
            channel,
            expected_cate,
            expected_cost,
            expected_incremental_contrib,
            expected_net_profit
        FROM retention_decisions
        WHERE {' AND '.join(clauses)}
        ORDER BY expected_net_profit DESC
        """
        df = self._query_df(sql, params=params)
        return df.to_csv(index=False)

    # ------------------------------------------------------------------
    # Screen 4: Interactive Profitability Optimizer + Decision Logs
    # ------------------------------------------------------------------
    def _load_optimizer_base_df(self) -> pd.DataFrame:
        if self._optimizer_base_df is not None:
            return self._optimizer_base_df

        sql = """
        SELECT
            u.msno,
            u.as_of_date,
            u.split,
            u.churn_probability,
            clv.risk_category,
            u.effective_monthly_mrr,
            u.retained_clv,
            u.value_risk_segment,
            u.uplift_persona,
            u.is_simulated_rct,
            u.cate_price_incentive,
            u.cate_engagement_nudge,
            u.cate_billing_recovery,
            f.latest_is_auto_renew,
            f.zero_pay_count_90d,
            f.cancel_count_30d,
            f.active_days_30d,
            f.engagement_velocity_14d,
            f.unique_songs_30d,
            f.days_since_last_listen
        FROM uplift_scores u
        INNER JOIN clv_intelligence clv
            ON u.msno = clv.msno AND u.as_of_date = clv.as_of_date
        INNER JOIN features f
            ON u.msno = f.msno AND u.as_of_date = f.as_of_date
        """
        self._optimizer_base_df = self._query_df(sql)
        return self._optimizer_base_df

    def _append_decision_log(self, entry: dict[str, Any]) -> None:
        self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.decision_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def run_interactive_optimizer(
        self,
        budget: float,
        gross_margin: float,
        capacity_overrides: dict[str, int] | None = None,
        cost_overrides: dict[str, float] | None = None,
        discount_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        base_df = self._load_optimizer_base_df()
        catalog = load_intervention_catalog(config=self.cfg)

        # Scale retained_clv linearly when user runs gross-margin sensitivity
        df_run = base_df.copy()
        margin_ratio = float(gross_margin) / max(self.cfg.economics.gross_margin, 1e-6)
        df_run["retained_clv"] = df_run["retained_clv"] * margin_ratio

        _, report = optimize_retention_portfolio(
            subscribers_df=df_run,
            catalog=catalog,
            budget=budget,
            capacity_overrides=capacity_overrides,
            cost_overrides=cost_overrides,
            discount_overrides=discount_overrides,
            gross_margin=gross_margin,
            seed=self.cfg.compute.random_seed,
        )

        milp = report["milp_summary"]
        log_entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "budget": round(float(budget), 2),
            "gross_margin": round(float(gross_margin), 4),
            "targeted_subscribers": milp["targeted_subscribers"],
            "total_expected_cost": milp["total_expected_cost"],
            "expected_incremental_saves": milp["expected_incremental_saves"],
            "expected_net_profit": milp["expected_net_profit"],
            "campaign_roi_pct": milp["campaign_roi_pct"],
            "profit_lift_vs_risk_only": report["profit_lift_vs_risk_only_discount"],
            "overrides_applied": {
                "capacities": capacity_overrides or {},
                "costs": cost_overrides or {},
                "discounts": discount_overrides or {},
            },
        }
        self._append_decision_log(log_entry)
        report["currency"] = self.cfg.economics.currency
        return report

    def get_decision_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.decision_log_path.exists():
            return []
        lines = [
            ln.strip()
            for ln in self.decision_log_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        entries = [json.loads(ln) for ln in lines[-limit:]]
        return list(reversed(entries))

    # ------------------------------------------------------------------
    # Screen 5: Experimentation (Labeled Synthetic RCT)
    # ------------------------------------------------------------------
    def get_experimentation_summary(self) -> dict[str, Any]:
        eval_report = self._read_artifact_json("uplift_evaluation.json")
        segment_uplift = self._df_to_records(
            self._query_df(
                """
                SELECT
                    value_risk_segment,
                    COUNT(*) AS subscribers,
                    ROUND(AVG(churn_probability), 4) AS avg_churn_prob,
                    ROUND(AVG(cate_price_incentive), 4) AS avg_cate_price,
                    ROUND(AVG(cate_engagement_nudge), 4) AS avg_cate_engagement,
                    ROUND(AVG(cate_billing_recovery), 4) AS avg_cate_billing
                FROM uplift_scores
                GROUP BY value_risk_segment
                ORDER BY avg_cate_price DESC
                """
            )
        )
        return {
            "currency": self.cfg.economics.currency,
            "is_simulated_rct": True,
            "evaluation": eval_report,
            "segment_uplift": segment_uplift,
        }

    # ------------------------------------------------------------------
    # Screen 6: GenAI Telemetry
    # ------------------------------------------------------------------
    def get_genai_telemetry(self, limit: int = 30) -> dict[str, Any]:
        tel_path = self.llm.telemetry_path
        eval_report = self._read_artifact_json("genai_evaluation.json")
        recent: list[dict[str, Any]] = []
        if tel_path.exists():
            lines = [
                ln.strip()
                for ln in tel_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            recent = [json.loads(ln) for ln in lines[-limit:]]
            recent.reverse()

        return {
            "provider": self.llm.provider,
            "model_name": self.llm.model_name,
            "live_credentials_active": self.llm.has_live_credentials(),
            "eval_summary": eval_report.get("summary_metrics", {}),
            "recent_calls": recent,
        }
