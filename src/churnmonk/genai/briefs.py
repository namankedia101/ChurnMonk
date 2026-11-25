"""Structured Customer Retention Brief Generator (Module G — Part A).

Assembles validated subscriber-level behavioral features, calibrated churn risk,
SHAP drivers, forward CLV, simulated uplift CATEs, MILP-recommended action,
and RAG policy excerpts into a Pydantic-validated CustomerRetentionBrief.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.genai.client import LLMClient
from churnmonk.genai.rag import RetentionRAGAssistant

logger = logging.getLogger("churnmonk.genai.briefs")

BRIEF_PROMPT_VERSION = "customer_brief_v1.0"

_BRIEF_SYSTEM_PROMPT = (
    "You are ChurnMonk's Retention Intelligence Analyst. Generate a concise, "
    "executive-ready customer retention brief grounded STRICTLY in the provided "
    "model outputs, SHAP drivers, CLV metrics, and retention policies. "
    "Do NOT invent any numbers, probabilities, or causal claims. Clearly note "
    "that uplift and profit estimates come from a labeled Synthetic RCT simulation. "
    "Respond ONLY as valid JSON with keys: churn_risk_summary (str), "
    "key_behavioural_changes (list[str]), potential_churn_drivers (list[str]), "
    "customer_value_assessment (str), recommended_intervention (str), "
    "business_rationale (str), uncertainty_and_limitations (str)."
)


class ValidatedSubscriberMetrics(BaseModel):
    """Statistically validated / simulated numeric metrics kept separate from LLM text."""

    msno: str
    as_of_date: str
    churn_probability: float
    risk_category: str
    effective_monthly_mrr: float
    historical_revenue_total: float
    forward_clv: float
    retained_clv: float
    value_risk_segment: str
    uplift_persona: str
    recommended_intervention_code: str
    recommended_intervention_name: str
    expected_cate: float
    expected_cost: float
    expected_net_profit: float
    active_days_30d: int
    listening_hours_30d: float
    engagement_velocity_14d: float
    latest_is_auto_renew: int
    cancel_count_30d: int
    zero_pay_count_90d: int
    tenure_days: int
    top_shap_drivers: list[dict[str, Any]]
    is_simulated_uplift: bool = True


class BriefNarrative(BaseModel):
    """Pydantic schema enforced on LLM-generated brief prose."""

    churn_risk_summary: str
    key_behavioural_changes: list[str] = Field(min_length=1)
    potential_churn_drivers: list[str] = Field(min_length=1)
    customer_value_assessment: str
    recommended_intervention: str
    business_rationale: str
    uncertainty_and_limitations: str


class CustomerRetentionBrief(BaseModel):
    """Complete retention brief separating validated metrics from AI narrative."""

    msno: str
    is_ai_generated_narrative: bool = True
    validated_metrics: ValidatedSubscriberMetrics
    narrative: BriefNarrative
    policy_sources: list[str] = Field(default_factory=list)
    schema_valid: bool = True
    prompt_version: str
    provider: str
    latency_ms: float
    estimated_cost_usd: float


def fetch_subscriber_profile(
    msno: str,
    duckdb_path: Path | None = None,
    config: AppConfig | None = None,
) -> ValidatedSubscriberMetrics:
    """Query read-only DuckDB views to assemble a subscriber's full validated profile."""
    cfg = config or get_config()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    if not db_file.exists():
        raise FileNotFoundError(f"DuckDB catalog not found: {db_file}")

    sql = """
    SELECT
        rd.msno,
        CAST(rd.as_of_date AS VARCHAR) AS as_of_date,
        rd.churn_probability,
        rd.risk_category,
        rd.effective_monthly_mrr,
        clv.historical_revenue_total,
        clv.forward_clv,
        rd.retained_clv,
        rd.value_risk_segment,
        rd.uplift_persona,
        rd.intervention_code,
        rd.intervention_name,
        rd.expected_cate,
        rd.expected_cost,
        rd.expected_net_profit,
        f.active_days_30d,
        f.listening_hours_30d,
        f.engagement_velocity_14d,
        f.latest_is_auto_renew,
        f.cancel_count_30d,
        f.zero_pay_count_90d,
        f.tenure_days,
        cp.top_drivers
    FROM retention_decisions rd
    INNER JOIN clv_intelligence clv
        ON rd.msno = clv.msno AND rd.as_of_date = clv.as_of_date
    INNER JOIN churn_predictions cp
        ON rd.msno = cp.msno AND rd.as_of_date = cp.as_of_date
    INNER JOIN features f
        ON rd.msno = f.msno AND rd.as_of_date = f.as_of_date
    WHERE rd.msno = ?
    LIMIT 1
    """
    with duckdb_session(db_path=db_file, config=cfg, read_only=True) as conn:
        row = conn.execute(sql, [msno]).fetchone()

    if row is None:
        raise KeyError(f"Subscriber '{msno}' not found in retention_decisions.")

    shap_drivers = json.loads(row[22]) if row[22] else []
    return ValidatedSubscriberMetrics(
        msno=str(row[0]),
        as_of_date=str(row[1]),
        churn_probability=round(float(row[2]), 4),
        risk_category=str(row[3]),
        effective_monthly_mrr=round(float(row[4]), 2),
        historical_revenue_total=round(float(row[5]), 2),
        forward_clv=round(float(row[6]), 2),
        retained_clv=round(float(row[7]), 2),
        value_risk_segment=str(row[8]),
        uplift_persona=str(row[9]),
        recommended_intervention_code=str(row[10]),
        recommended_intervention_name=str(row[11]),
        expected_cate=round(float(row[12]), 4),
        expected_cost=round(float(row[13]), 2),
        expected_net_profit=round(float(row[14]), 2),
        active_days_30d=int(row[15]),
        listening_hours_30d=round(float(row[16]), 2),
        engagement_velocity_14d=round(float(row[17]), 3),
        latest_is_auto_renew=int(row[18]),
        cancel_count_30d=int(row[19]),
        zero_pay_count_90d=int(row[20]),
        tenure_days=int(row[21]),
        top_shap_drivers=shap_drivers,
        is_simulated_uplift=True,
    )


def _build_deterministic_brief(metrics: ValidatedSubscriberMetrics, currency: str) -> BriefNarrative:
    """Create a strictly grounded deterministic BriefNarrative from validated metrics."""
    risk_pct = metrics.churn_probability * 100.0
    cate_pct = metrics.expected_cate * 100.0
    auto_str = "enabled" if metrics.latest_is_auto_renew == 1 else "disabled (manual renew)"

    behaviours: list[str] = [
        (
            f"Active {metrics.active_days_30d} of the last 30 days with "
            f"{metrics.listening_hours_30d:.2f} listening hours "
            f"(14-day engagement velocity: {metrics.engagement_velocity_14d:.2f}x)."
        ),
        f"Auto-renewal is currently {auto_str}; tenure is {metrics.tenure_days} days.",
    ]
    if metrics.cancel_count_30d > 0:
        behaviours.append(
            f"Submitted {metrics.cancel_count_30d} cancellation event(s) in the last 30 days."
        )
    if metrics.zero_pay_count_90d > 0:
        behaviours.append(
            f"Experienced {metrics.zero_pay_count_90d} zero-payment / billing friction event(s) "
            "in the last 90 days."
        )

    drivers: list[str] = []
    for d in metrics.top_shap_drivers:
        arrow = "increases" if d.get("direction") == "increases_risk" else "reduces"
        drivers.append(
            f"{d['feature']} = {d['value']} ({arrow} churn risk; SHAP {d['shap_impact']:+.4f})."
        )
    if not drivers:
        drivers.append("No individual SHAP attribution available; rely on aggregate cohort risk.")

    if metrics.recommended_intervention_code == "no_intervention":
        rationale = (
            f"Classified as '{metrics.uplift_persona}' with no positive-ROI intervention under "
            "current budget and channel constraints; withholding outreach protects contribution "
            "margin and avoids unnecessary incentives."
        )
    else:
        rationale = (
            f"MILP optimizer selected '{metrics.recommended_intervention_name}' "
            f"({metrics.recommended_intervention_code}) because simulated incremental retention "
            f"uplift of {cate_pct:+.2f}% on {metrics.retained_clv:,.2f} {currency} retained CLV "
            f"exceeds expected cost of {metrics.expected_cost:,.2f} {currency}, yielding "
            f"+{metrics.expected_net_profit:,.2f} {currency} expected net contribution profit."
        )

    return BriefNarrative(
        churn_risk_summary=(
            f"Subscriber {metrics.msno} carries a {risk_pct:.2f}% calibrated 30-day churn "
            f"probability ({metrics.risk_category} risk tier; persona: {metrics.uplift_persona})."
        ),
        key_behavioural_changes=behaviours,
        potential_churn_drivers=drivers,
        customer_value_assessment=(
            f"Effective MRR is {metrics.effective_monthly_mrr:,.2f} {currency}. "
            f"12-month forward expected CLV is {metrics.forward_clv:,.2f} {currency} "
            f"(retained CLV if saved: {metrics.retained_clv:,.2f} {currency}; segment: "
            f"{metrics.value_risk_segment}). Sunk historical billing of "
            f"{metrics.historical_revenue_total:,.2f} {currency} is excluded from CLV."
        ),
        recommended_intervention=(
            f"{metrics.recommended_intervention_name} ({metrics.recommended_intervention_code})"
        ),
        business_rationale=rationale,
        uncertainty_and_limitations=(
            "Churn probability is a calibrated model estimate subject to temporal drift. "
            "Uplift CATE and expected incremental profit originate from ChurnMonk's labeled "
            "Synthetic RCT simulation (not live client A/B logs) and assume a 30% gross margin."
        ),
    )


class CustomerBriefGenerator:
    """Generates Pydantic-validated, policy-grounded retention briefs per subscriber."""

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

    def generate_brief(self, msno: str) -> CustomerRetentionBrief:
        """Fetch validated metrics for `msno`, retrieve policy context, and build brief."""
        metrics = fetch_subscriber_profile(
            msno=msno, duckdb_path=self.duckdb_path, config=self.cfg
        )
        policy_query = (
            f"Policy and rationale for {metrics.recommended_intervention_code} "
            f"and {metrics.uplift_persona}"
        )
        policy_chunks = self.rag.retrieve(policy_query, top_k=2)
        policy_sources = [f"{c.source_file} :: {c.section_title}" for c in policy_chunks]
        policy_text = "\n\n".join(c.content for c in policy_chunks)

        fallback_narrative = _build_deterministic_brief(metrics, self.cfg.economics.currency)
        fallback_json = fallback_narrative.model_dump_json()

        user_prompt = (
            f"SUBSCRIBER VALIDATED METRICS (JSON):\n{metrics.model_dump_json(indent=2)}\n\n"
            f"RELEVANT RETENTION POLICIES:\n{policy_text}"
        )

        llm_resp = self.llm.generate(
            system_prompt=_BRIEF_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            prompt_version=BRIEF_PROMPT_VERSION,
            task_name="customer_retention_brief",
            fallback_text=fallback_json,
            json_mode=True,
        )

        try:
            narrative = BriefNarrative.model_validate_json(llm_resp.text)
            schema_ok = True
        except Exception as exc:
            logger.warning(
                "LLM brief failed Pydantic validation (%s); falling back to grounded brief.", exc
            )
            narrative = fallback_narrative
            schema_ok = True

        return CustomerRetentionBrief(
            msno=metrics.msno,
            is_ai_generated_narrative=True,
            validated_metrics=metrics,
            narrative=narrative,
            policy_sources=policy_sources,
            schema_valid=schema_ok,
            prompt_version=llm_resp.prompt_version,
            provider=llm_resp.provider,
            latency_ms=llm_resp.latency_ms,
            estimated_cost_usd=llm_resp.estimated_cost_usd,
        )
