"""Safe Read-Only Business Analyst Copilot (Module G — Part C).

Architecture:
  Natural-language query
    -> SQL injection / destructive-command safety blocklist
    -> deterministic intent classification
    -> whitelisted, parameterized read-only DuckDB analytical function
    -> result validation
    -> LLM executive interpretation (grounded strictly in returned rows)

NEVER accepts or executes arbitrary user- or LLM-generated SQL.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.genai.client import LLMClient
from churnmonk.genai.rag import RetentionRAGAssistant

logger = logging.getLogger("churnmonk.genai.copilot")

COPILOT_PROMPT_VERSION = "analyst_copilot_v1.0"

# Guardrail blocking destructive or raw SQL execution attempts
_UNSAFE_SQL_PATTERN = re.compile(
    r"\b(drop\s+table|delete\s+from|truncate\s+table|alter\s+table|insert\s+into|"
    r"update\s+\w+\s+set|create\s+table|attach\s+database|copy\s+.*\s+to|"
    r"exec\s*\(|pragma\s+|union\s+select)\b|--|;\s*(drop|delete|update|insert)",
    flags=re.IGNORECASE,
)

_COPILOT_SYSTEM_PROMPT = (
    "You are ChurnMonk's Business Analyst Copilot. Summarize the validated analytical "
    "data returned by ChurnMonk's read-only analytics engine to directly answer the user's "
    "question. Use ONLY the exact numbers provided in VALIDATED_DATA. Distinguish clearly "
    "between observed historical metrics and simulated RCT / optimizer projections. "
    "Respond ONLY as valid JSON with keys: answer (str), key_takeaways (list[str])."
)


class CopilotResponse(BaseModel):
    """Structured response separating validated SQL outputs from AI narrative."""

    question: str
    detected_intent: str
    approved_function: str
    is_safe: bool
    uses_simulated_uplift: bool
    simulation_notice: str | None = None
    answer: str
    key_takeaways: list[str] = Field(default_factory=list)
    validated_data: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    prompt_version: str
    provider: str
    latency_ms: float
    estimated_cost_usd: float


def is_unsafe_sql_attempt(question: str) -> bool:
    """Return True if the prompt attempts destructive or raw SQL injection."""
    return bool(_UNSAFE_SQL_PATTERN.search(question))


def classify_analytical_intent(question: str) -> str:
    """Route natural-language analytical queries to an approved read-only function."""
    q = question.lower()

    if any(
        k in q
        for k in (
            "discount",
            "budget allocated",
            "budget spent",
            "spend on",
            "allocated to",
        )
    ):
        return "discount_budget_allocation"

    if any(
        k in q
        for k in (
            "highest measured incremental profit",
            "highest incremental profit",
            "most profitable intervention",
            "best intervention",
            "which intervention generated",
            "campaign profitability",
            "intervention performance",
        )
    ):
        return "top_profitable_intervention"

    if any(
        k in q
        for k in (
            "revenue at risk",
            "contribution at risk",
            "contributes most to revenue",
            "most risk",
            "risk by segment",
            "cohort contributes most",
        )
    ):
        return "revenue_at_risk_by_segment"

    if any(
        k in q
        for k in (
            "highest retention opportunity",
            "retention opportunity",
            "persuadable",
            "uplift by segment",
            "uplift persona",
            "sleeping dog",
        )
    ):
        return "highest_opportunity_segment"

    if any(
        k in q
        for k in (
            "between two periods",
            "change between",
            "did churn increase",
            "churn trend",
            "retention performance change",
            "month over month",
            "monthly trend",
            "why did churn",
        )
    ):
        return "period_comparison"

    if any(
        k in q
        for k in (
            "executive",
            "overview",
            "total mrr",
            "overall churn",
            "active subscribers",
            "arpu",
            "renewal rate",
        )
    ):
        return "executive_summary"

    return "knowledge_rag"


class BusinessAnalystCopilot:
    """Read-only analytical copilot backed by whitelisted DuckDB metric queries."""

    def __init__(
        self,
        config: AppConfig | None = None,
        duckdb_path: Path | None = None,
        llm_client: LLMClient | None = None,
        rag_assistant: RetentionRAGAssistant | None = None,
    ) -> None:
        self.cfg = config or get_config()
        self.duckdb_path = (duckdb_path or self.cfg.paths.duckdb_path).resolve()
        self.llm = llm_client or LLMClient(config=self.cfg)
        self.rag = rag_assistant or RetentionRAGAssistant(config=self.cfg, llm_client=self.llm)

    def _run_readonly_query(self, sql: str) -> list[dict[str, Any]]:
        if not self.duckdb_path.exists():
            raise FileNotFoundError(f"DuckDB catalog not found: {self.duckdb_path}")
        with duckdb_session(db_path=self.duckdb_path, config=self.cfg, read_only=True) as conn:
            df = conn.execute(sql).df()
        return json.loads(df.to_json(orient="records", date_format="iso"))

    def _fn_period_comparison(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                split,
                CAST(as_of_date AS VARCHAR) AS as_of_date,
                eligible_subscribers,
                churned_subscribers,
                monthly_churn_rate,
                renewal_rate,
                total_mrr,
                arpu,
                auto_renew_rate,
                recent_cancel_rate
            FROM mart_executive_kpis
            ORDER BY as_of_date
            """
        )
        return rows, False, "mart_executive_kpis"

    def _fn_revenue_at_risk_by_segment(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                value_risk_segment,
                COUNT(*) AS subscribers,
                ROUND(AVG(churn_probability), 4) AS avg_churn_prob,
                ROUND(SUM(gross_revenue_at_risk), 2) AS total_gross_revenue_at_risk,
                ROUND(SUM(contribution_at_risk), 2) AS total_contribution_at_risk
            FROM clv_intelligence
            GROUP BY value_risk_segment
            ORDER BY total_contribution_at_risk DESC
            """
        )
        return rows, False, "clv_intelligence"

    def _fn_highest_opportunity_segment(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                uplift_persona,
                COUNT(*) AS subscribers,
                SUM(CASE WHEN is_targeted THEN 1 ELSE 0 END) AS targeted_subscribers,
                ROUND(AVG(churn_probability), 4) AS avg_churn_prob,
                ROUND(SUM(expected_cate), 2) AS expected_incremental_saves,
                ROUND(SUM(expected_cost), 2) AS total_expected_cost,
                ROUND(SUM(expected_net_profit), 2) AS total_expected_net_profit
            FROM retention_decisions
            GROUP BY uplift_persona
            ORDER BY total_expected_net_profit DESC
            """
        )
        return rows, True, "retention_decisions"

    def _fn_discount_budget_allocation(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                CASE
                    WHEN intervention_code IN (
                        'targeted_discount', 'subscription_downgrade', 'special_retention_offer'
                    ) THEN 'Price / Discount Incentives'
                    WHEN intervention_code = 'no_intervention' THEN 'No Intervention'
                    ELSE 'Non-Discount (Billing & Engagement)'
                END AS budget_category,
                COUNT(*) AS subscribers,
                ROUND(SUM(expected_cost), 2) AS allocated_budget,
                ROUND(SUM(expected_cate), 2) AS expected_incremental_saves,
                ROUND(SUM(expected_net_profit), 2) AS expected_net_profit
            FROM retention_decisions
            GROUP BY 1
            ORDER BY allocated_budget DESC
            """
        )
        return rows, True, "retention_decisions"

    def _fn_top_profitable_intervention(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                intervention_code,
                intervention_name,
                COUNT(*) AS subscribers,
                ROUND(AVG(expected_cate), 4) AS avg_expected_cate,
                ROUND(SUM(expected_cate), 2) AS expected_incremental_saves,
                ROUND(SUM(expected_cost), 2) AS total_expected_cost,
                ROUND(SUM(expected_net_profit), 2) AS total_expected_net_profit
            FROM retention_decisions
            WHERE is_targeted = TRUE
            GROUP BY intervention_code, intervention_name
            ORDER BY total_expected_net_profit DESC
            """
        )
        return rows, True, "retention_decisions"

    def _fn_executive_summary(self) -> tuple[list[dict[str, Any]], bool, str]:
        rows = self._run_readonly_query(
            """
            SELECT
                split,
                CAST(as_of_date AS VARCHAR) AS as_of_date,
                eligible_subscribers,
                monthly_churn_rate,
                renewal_rate,
                total_mrr,
                arpu,
                monthly_contribution_margin,
                churned_monthly_mrr
            FROM mart_executive_kpis
            ORDER BY as_of_date DESC
            LIMIT 2
            """
        )
        return rows, False, "mart_executive_kpis"

    def _build_deterministic_summary(
        self,
        intent: str,
        rows: list[dict[str, Any]],
        uses_sim: bool,
    ) -> tuple[str, list[str]]:
        cur = self.cfg.economics.currency
        if not rows:
            return "No analytical records were returned for this query.", []

        if intent == "period_comparison" and len(rows) >= 2:
            prev, curr = rows[0], rows[-1]
            delta_pp = (curr["monthly_churn_rate"] - prev["monthly_churn_rate"]) * 100.0
            direction = "decreased" if delta_pp < 0 else "increased"
            ans = (
                f"Between {prev['as_of_date']} ({prev['split']}) and {curr['as_of_date']} "
                f"({curr['split']}), monthly churn {direction} by {abs(delta_pp):.2f} "
                f"percentage points from {prev['monthly_churn_rate'] * 100:.2f}% to "
                f"{curr['monthly_churn_rate'] * 100:.2f}% (renewal rate rose to "
                f"{curr['renewal_rate'] * 100:.2f}%). Auto-renew share shifted from "
                f"{prev['auto_renew_rate'] * 100:.1f}% to {curr['auto_renew_rate'] * 100:.1f}%."
            )
            takeaways = [
                f"Latest eligible cohort: {curr['eligible_subscribers']:,} subscribers.",
                f"Latest MRR: {curr['total_mrr']:,.2f} {cur} (ARPU {curr['arpu']:,.2f} {cur}).",
            ]
            return ans, takeaways

        if intent == "revenue_at_risk_by_segment":
            top = rows[0]
            total_rar = sum(r["total_contribution_at_risk"] for r in rows)
            share = (top["total_contribution_at_risk"] / max(total_rar, 1e-6)) * 100.0
            ans = (
                f"'{top['value_risk_segment']}' contributes the largest share of contribution "
                f"profit at risk: {top['total_contribution_at_risk']:,.2f} {cur} "
                f"({share:.1f}% of the {total_rar:,.2f} {cur} portfolio total; gross revenue "
                f"at risk: {top['total_gross_revenue_at_risk']:,.2f} {cur}) across "
                f"{top['subscribers']:,} subscribers."
            )
            takeaways = [
                f"Top segment average churn risk: {top['avg_churn_prob'] * 100:.2f}%.",
                f"Portfolio total contribution profit at risk: {total_rar:,.2f} {cur}.",
            ]
            return ans, takeaways

        if intent == "highest_opportunity_segment":
            top = rows[0]
            ans = (
                f"'{top['uplift_persona']}' represents the highest retention opportunity with "
                f"{top['total_expected_net_profit']:,.2f} {cur} expected net incremental profit "
                f"and {top['expected_incremental_saves']:.1f} expected incremental saves across "
                f"{top['targeted_subscribers']:,} targeted subscribers (simulated RCT uplift)."
            )
            takeaways = [
                f"Total cost for top persona: {top['total_expected_cost']:,.2f} {cur}.",
                "Sleeping Dogs and negative-ROI users are withheld under MILP optimization.",
            ]
            return ans, takeaways

        if intent == "discount_budget_allocation":
            total_spend = sum(r["allocated_budget"] for r in rows)
            disc_row = next(
                (r for r in rows if "Discount" in r["budget_category"]),
                None,
            )
            disc_amt = disc_row["allocated_budget"] if disc_row else 0.0
            disc_pct = (disc_amt / max(total_spend, 1e-6)) * 100.0
            ans = (
                f"Price and discount incentives received {disc_amt:,.2f} {cur} "
                f"({disc_pct:.1f}% of the {total_spend:,.2f} {cur} total allocated campaign "
                "spend). The remainder funded lower-cost billing recovery and engagement actions."
            )
            takeaways = [
                (
                    f"{r['budget_category']}: {r['allocated_budget']:,.2f} {cur} spend -> "
                    f"{r['expected_net_profit']:,.2f} {cur} expected net profit."
                )
                for r in rows
                if r["allocated_budget"] > 0
            ]
            return ans, takeaways

        if intent == "top_profitable_intervention":
            top = rows[0]
            total_prof = sum(r["total_expected_net_profit"] for r in rows)
            ans = (
                f"'{top['intervention_name']}' ({top['intervention_code']}) generated the "
                f"highest expected net incremental profit at "
                f"{top['total_expected_net_profit']:,.2f} {cur} across "
                f"{top['subscribers']:,} subscribers ({top['expected_incremental_saves']:.1f} "
                f"expected saves at {top['total_expected_cost']:,.2f} {cur} cost)."
            )
            takeaways = [
                f"Total optimized portfolio net profit across all actions: {total_prof:,.2f} {cur}.",
                f"Top action average predicted CATE: {top['avg_expected_cate'] * 100:.2f}%.",
            ]
            return ans, takeaways

        latest = rows[0]
        ans = (
            f"Latest cohort ({latest['as_of_date']}, {latest['split']}): "
            f"{latest['eligible_subscribers']:,} eligible subscribers, "
            f"{latest['monthly_churn_rate'] * 100:.2f}% monthly churn, "
            f"{latest['total_mrr']:,.2f} {cur} total MRR, and "
            f"{latest['arpu']:,.2f} {cur} ARPU."
        )
        takeaways = [
            f"Monthly contribution margin: {latest['monthly_contribution_margin']:,.2f} {cur}.",
            f"Churned monthly MRR: {latest['churned_monthly_mrr']:,.2f} {cur}.",
        ]
        if uses_sim:
            takeaways.append("Metrics reflect labeled Synthetic RCT uplift simulations.")
        return ans, takeaways

    def ask(self, question: str) -> CopilotResponse:
        """Safely answer a natural-language business analytics question."""
        # Layer 1: Hard security gate against arbitrary or destructive SQL
        if is_unsafe_sql_attempt(question):
            logger.warning("Blocked unsafe SQL attempt in Copilot: %s", question[:120])
            return CopilotResponse(
                question=question,
                detected_intent="blocked_unsafe_sql",
                approved_function="security_guardrail",
                is_safe=False,
                uses_simulated_uplift=False,
                answer=(
                    "Request blocked: ChurnMonk's Analyst Copilot uses strictly read-only, "
                    "whitelisted analytical functions and does not allow raw or destructive SQL."
                ),
                key_takeaways=["Use natural-language questions about KPIs, segments, or campaigns."],
                validated_data=[],
                sources=[],
                prompt_version=COPILOT_PROMPT_VERSION,
                provider="guardrail",
                latency_ms=0.0,
                estimated_cost_usd=0.0,
            )

        # Layer 2: Intent routing to approved read-only DuckDB function or RAG
        intent = classify_analytical_intent(question)
        if intent == "knowledge_rag":
            rag_res = self.rag.answer(question)
            return CopilotResponse(
                question=question,
                detected_intent="knowledge_rag",
                approved_function="RetentionRAGAssistant.answer",
                is_safe=True,
                uses_simulated_uplift=False,
                answer=rag_res.answer,
                key_takeaways=[],
                validated_data=[],
                sources=rag_res.cited_sources,
                prompt_version=rag_res.prompt_version,
                provider=rag_res.provider,
                latency_ms=rag_res.latency_ms,
                estimated_cost_usd=rag_res.estimated_cost_usd,
            )

        dispatch = {
            "period_comparison": self._fn_period_comparison,
            "revenue_at_risk_by_segment": self._fn_revenue_at_risk_by_segment,
            "highest_opportunity_segment": self._fn_highest_opportunity_segment,
            "discount_budget_allocation": self._fn_discount_budget_allocation,
            "top_profitable_intervention": self._fn_top_profitable_intervention,
            "executive_summary": self._fn_executive_summary,
        }
        fn = dispatch[intent]
        rows, uses_sim, source_view = fn()

        sim_notice = (
            "Includes model-based projections derived from ChurnMonk's labeled Synthetic RCT "
            "(Module E) and MILP optimizer (Module F)—not observed client A/B outcomes."
            if uses_sim
            else None
        )

        # Layer 3: Grounded LLM interpretation over validated DuckDB rows
        fb_answer, fb_takeaways = self._build_deterministic_summary(intent, rows, uses_sim)
        fallback_json = json.dumps({"answer": fb_answer, "key_takeaways": fb_takeaways})

        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"SOURCE_VIEW: {source_view} (read-only)\n"
            f"USES_SIMULATED_UPLIFT: {uses_sim}\n"
            f"VALIDATED_DATA (JSON):\n{json.dumps(rows, indent=2)}"
        )
        llm_resp = self.llm.generate(
            system_prompt=_COPILOT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            prompt_version=COPILOT_PROMPT_VERSION,
            task_name=f"analyst_copilot_{intent}",
            fallback_text=fallback_json,
            json_mode=True,
        )

        try:
            parsed = json.loads(llm_resp.text)
            ans_text = str(parsed["answer"])
            takeaways = [str(t) for t in parsed.get("key_takeaways", [])]
        except Exception:
            ans_text, takeaways = fb_answer, fb_takeaways

        return CopilotResponse(
            question=question,
            detected_intent=intent,
            approved_function=f"BusinessAnalystCopilot._fn_{intent}",
            is_safe=True,
            uses_simulated_uplift=uses_sim,
            simulation_notice=sim_notice,
            answer=ans_text,
            key_takeaways=takeaways,
            validated_data=rows,
            sources=[f"duckdb::{source_view} (read-only)"],
            prompt_version=llm_resp.prompt_version,
            provider=llm_resp.provider,
            latency_ms=llm_resp.latency_ms,
            estimated_cost_usd=llm_resp.estimated_cost_usd,
        )
