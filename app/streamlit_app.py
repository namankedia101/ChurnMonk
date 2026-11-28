"""ChurnMonk — 6-Screen Subscription Retention & Profitability Intelligence UI.

Consumes the ChurnMonk FastAPI backend over HTTP (zero direct DB access).
Screens:
  1. Executive Overview
  2. Customer Intelligence (with AI Retention Brief Generator)
  3. Retention Campaigns (with CRM CSV Export)
  4. Profitability Optimizer (interactive MILP what-if + Decision Audit Logs)
  5. Experimentation (clearly labeled Synthetic RCT & S/T/X-Learner Uplift)
  6. GenAI Analyst (Safe Read-Only Copilot, RAG Assistant & Telemetry)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure sibling import of api_client works regardless of working directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api_client import APIError, ChurnMonkAPIClient  # noqa: E402

st.set_page_config(
    page_title="ChurnMonk | Retention & Profitability Intelligence",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

SCREENS: tuple[str, ...] = (
    "1. Executive Overview",
    "2. Customer Intelligence",
    "3. Retention Campaigns",
    "4. Profitability Optimizer",
    "5. Experimentation (Simulated RCT)",
    "6. GenAI Analyst",
)


@st.cache_resource
def get_api_client() -> ChurnMonkAPIClient:
    api_url = None
    try:
        api_url = st.secrets.get("CHURNMONK_API_URL")
    except Exception:
        api_url = None
    resolved = str(api_url or os.getenv("CHURNMONK_API_URL", "http://127.0.0.1:8000"))
    return ChurnMonkAPIClient(base_url=resolved, timeout=90.0)


@st.cache_data(ttl=60, show_spinner=False)
def load_overview() -> dict[str, Any]:
    return get_api_client().executive_overview()


@st.cache_data(ttl=60, show_spinner=False)
def load_campaigns() -> dict[str, Any]:
    return get_api_client().campaigns_summary()


@st.cache_data(ttl=60, show_spinner=False)
def load_experimentation() -> dict[str, Any]:
    return get_api_client().experimentation_summary()


def render_sidebar() -> str:
    """Render navigation, backend health badge, and data-governance notice."""
    st.sidebar.markdown("## ChurnMonk")
    st.sidebar.caption("Subscription Retention & Profitability Intelligence")
    st.sidebar.divider()

    selected = st.sidebar.radio("Navigation", SCREENS, index=0)
    st.sidebar.divider()

    try:
        health = get_api_client().health()
        st.sidebar.success(f"API Online (v{health['version']})")
        llm_mode = "Live" if health["llm_live_credentials"] else "Grounded Fallback"
        st.sidebar.caption(
            f"Env: `{health['environment']}` | LLM: `{health['llm_provider']}` ({llm_mode})"
        )
    except APIError as exc:
        st.sidebar.error("API Offline")
        st.sidebar.caption(str(exc))

    st.sidebar.divider()
    st.sidebar.info(
        "Governance Notice: Causal uplift & optimizer profit projections use "
        "ChurnMonk's labeled Synthetic RCT (Module E) and are clearly separated "
        "from observed historical metrics."
    )
    return selected


# ==============================================================================
# SCREEN 1 — EXECUTIVE OVERVIEW
# ==============================================================================
def render_executive_overview() -> None:
    st.title("Executive Overview")
    st.caption(
        "Portfolio subscription health, 30-day churn exposure, forward CLV, "
        "and MILP-optimized retention profitability."
    )

    data = load_overview()
    cur = data["currency"]
    kpis = data["executive_kpis"]
    latest = kpis[-1]
    prev = kpis[-2] if len(kpis) >= 2 else None

    clv = data.get("clv_totals", {})
    opt = data.get("optimization_headline", {})
    risk_df = pd.DataFrame(data.get("risk_distribution", []))

    high_risk_subs = 0
    if not risk_df.empty:
        mask = risk_df["risk_category"].isin(["Critical", "High"])
        high_risk_subs = int(risk_df.loc[mask, "subscribers"].sum())

    churn_delta = None
    if prev is not None:
        delta_pp = (latest["monthly_churn_rate"] - prev["monthly_churn_rate"]) * 100.0
        churn_delta = f"{delta_pp:+.2f} pp vs prior"

    # Row 1: Core Observed Subscription Health
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Eligible Subscribers (Latest)", f"{int(latest['eligible_subscribers']):,}")
    r1c2.metric("Active Paid Subscribers", f"{int(latest['active_paid_subscribers']):,}")
    r1c3.metric(
        "Monthly Churn Rate",
        f"{latest['monthly_churn_rate'] * 100:.2f}%",
        delta=churn_delta,
        delta_color="inverse",
    )
    r1c4.metric("Monthly Renewal Rate", f"{latest['renewal_rate'] * 100:.2f}%")

    # Row 2: Value at Risk & Optimized Retention Opportunity
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("High & Critical Risk Subs", f"{high_risk_subs:,}")
    r2c2.metric(
        f"Contribution Profit at Risk ({cur})",
        f"{clv.get('total_contribution_at_risk', 0.0):,.0f}",
        help="Model-estimated 12m forward contribution exposed to upcoming 30d churn.",
    )
    r2c3.metric(
        f"Optimized Net Profit ({cur})*",
        f"{opt.get('expected_net_profit', 0.0):,.0f}",
        delta=f"+{data.get('profit_lift_vs_risk_only', 0.0):,.0f} vs Risk-Only",
        help="Simulated RCT + MILP expected net incremental contribution profit.",
    )
    r2c4.metric(
        "Campaign ROI (%)*",
        f"{opt.get('campaign_roi_pct', 0.0):.1f}%",
        delta=f"{opt.get('expected_incremental_saves', 0.0):.1f} est. saves",
    )

    st.caption(
        f"*Champion churn model: `{data.get('champion_churn_model')}` | "
        f"Gross margin assumption: `{data.get('gross_margin', 0.30) * 100:.0f}%` | "
        "Metrics marked with * incorporate labeled Synthetic RCT uplift simulations."
    )
    st.divider()

    # Charts Row 1: Monthly MRR & Lifecycle Segments
    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("Monthly Recurring Revenue (MRR) Trend")
        trends_df = pd.DataFrame(data.get("monthly_trends", []))
        if not trends_df.empty:
            trends_df["billing_month"] = pd.to_datetime(trends_df["billing_month"]).dt.strftime(
                "%Y-%m"
            )
            fig_mrr = px.bar(
                trends_df,
                x="billing_month",
                y="total_mrr",
                text_auto=".2s",
                labels={"billing_month": "Billing Month", "total_mrr": f"Total MRR ({cur})"},
            )
            fig_mrr.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_mrr, use_container_width=True)

    with ch2:
        st.subheader("Churn Rate by Lifecycle Segment")
        seg_df = pd.DataFrame(data.get("lifecycle_segments", []))
        if not seg_df.empty:
            seg_df["churn_pct"] = seg_df["churn_rate"] * 100.0
            fig_seg = px.bar(
                seg_df.sort_values("churn_pct"),
                x="churn_pct",
                y="lifecycle_segment",
                orientation="h",
                text_auto=".1f",
                labels={"churn_pct": "Monthly Churn (%)", "lifecycle_segment": "Segment"},
            )
            fig_seg.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_seg, use_container_width=True)

    # Charts Row 2: Tenure Cohort Retention & Risk Distribution
    ch3, ch4 = st.columns(2)
    with ch3:
        st.subheader("Tenure Cohort Churn vs. Renewal")
        coh_df = pd.DataFrame(data.get("cohort_retention", []))
        if not coh_df.empty:
            coh_df["churn_pct"] = coh_df["churn_rate"] * 100.0
            fig_coh = px.line(
                coh_df,
                x="tenure_band",
                y="churn_pct",
                markers=True,
                labels={"tenure_band": "Tenure Band", "churn_pct": "Churn Rate (%)"},
            )
            fig_coh.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_coh, use_container_width=True)

    with ch4:
        st.subheader("Contribution Profit at Risk by Risk Tier")
        if not risk_df.empty:
            tier_order = ["Critical", "High", "Medium", "Low"]
            risk_df["risk_category"] = pd.Categorical(
                risk_df["risk_category"], categories=tier_order, ordered=True
            )
            risk_df = risk_df.sort_values("risk_category")
            fig_risk = px.bar(
                risk_df,
                x="risk_category",
                y="total_contribution_at_risk",
                text_auto=".2s",
                labels={
                    "risk_category": "Calibrated Risk Tier",
                    "total_contribution_at_risk": f"Contribution at Risk ({cur})",
                },
            )
            fig_risk.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_risk, use_container_width=True)


# ==============================================================================
# SCREEN 2 — CUSTOMER INTELLIGENCE
# ==============================================================================
def render_customer_intelligence() -> None:
    st.title("Customer Intelligence")
    st.caption(
        "Inspect subscriber-level churn probability, behavioral engagement, forward CLV, "
        "SHAP risk drivers, and generate source-grounded AI retention briefs."
    )

    client = get_api_client()

    # Search & Filter Controls
    fc1, fc2, fc3, fc4 = st.columns([2, 1, 1, 1])
    search_q = fc1.text_input("Search Subscriber ID (msno)", placeholder="e.g. SYN_0016407")
    risk_filter = fc2.selectbox("Risk Tier", ["All", "Critical", "High", "Medium", "Low"])
    persona_filter = fc3.selectbox(
        "Uplift Persona", ["All", "Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    )
    action_filter = fc4.selectbox(
        "Recommended Action",
        [
            "All",
            "payment_recovery",
            "personalized_discovery",
            "reengagement_notification",
            "automated_reactivation",
            "subscription_downgrade",
            "targeted_discount",
            "special_retention_offer",
            "no_intervention",
        ],
    )

    resp = client.list_customers(
        search=search_q or None,
        risk_category=risk_filter,
        intervention_code=action_filter,
        uplift_persona=persona_filter,
        limit=100,
    )
    cust_df = pd.DataFrame(resp.get("customers", []))

    if cust_df.empty:
        st.warning("No subscribers matched the current filters.")
        return

    display_df = cust_df[
        [
            "msno",
            "risk_category",
            "churn_probability",
            "effective_monthly_mrr",
            "retained_clv",
            "uplift_persona",
            "intervention_code",
            "expected_cate",
            "expected_cost",
            "expected_net_profit",
        ]
    ].copy()
    display_df["churn_probability"] = (display_df["churn_probability"] * 100).round(2)
    display_df["expected_cate"] = (display_df["expected_cate"] * 100).round(2)
    display_df.columns = [
        "Subscriber",
        "Risk",
        "Churn %",
        "MRR",
        "Retained CLV",
        "Persona",
        "Recommended Action",
        "Est. CATE %",
        "Est. Cost",
        "Est. Net Profit",
    ]
    st.dataframe(display_df, use_container_width=True, height=260, hide_index=True)

    st.divider()
    selected_msno = st.selectbox(
        "Select Subscriber to Deep-Dive",
        options=cust_df["msno"].tolist(),
        index=0,
    )

    detail = client.customer_detail(selected_msno)
    prof = detail["profile"]
    beh = detail.get("behavioral_snapshot", {})
    upl = detail.get("uplift_breakdown", {})
    cur = detail["currency"]

    st.subheader(f"Subscriber Profile: `{selected_msno}`")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("30d Churn Risk", f"{prof['churn_probability'] * 100:.2f}%", prof["risk_category"])
    m2.metric(f"Forward CLV ({cur})", f"{prof['forward_clv']:,.2f}", f"MRR: {prof['effective_monthly_mrr']:.0f}")
    m3.metric(f"Retained CLV ({cur})", f"{prof['retained_clv']:,.2f}", prof["uplift_persona"])
    m4.metric("Recommended Action", prof["recommended_intervention_code"])
    m5.metric(
        f"Expected Net Profit ({cur})*",
        f"{prof['expected_net_profit']:+.2f}",
        f"Cost: {prof['expected_cost']:.2f}",
    )

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Top SHAP Churn Risk Drivers**")
        shap_df = pd.DataFrame(prof.get("top_shap_drivers", []))
        if not shap_df.empty:
            fig_shap = px.bar(
                shap_df.sort_values("shap_impact"),
                x="shap_impact",
                y="feature",
                color="direction",
                orientation="h",
                hover_data=["value"],
                color_discrete_map={
                    "increases_risk": "#D9534F",
                    "reduces_risk": "#2E8B57",
                },
                labels={"shap_impact": "SHAP Log-Odds Impact", "feature": "Feature"},
            )
            fig_shap.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_shap, use_container_width=True)

    with right_col:
        st.markdown("**Behavioral Activity & Simulated Uplift Archetypes**")
        if beh:
            win_df = pd.DataFrame(
                {
                    "Window": ["Last 7d", "Last 14d", "Last 30d"],
                    "Active Days": [
                        beh.get("active_days_7d", 0),
                        beh.get("active_days_14d", 0),
                        beh.get("active_days_30d", 0),
                    ],
                    "Listening Hours": [
                        beh.get("listening_hours_7d", 0.0),
                        beh.get("listening_hours_14d", 0.0),
                        beh.get("listening_hours_30d", 0.0),
                    ],
                }
            )
            fig_beh = px.bar(
                win_df,
                x="Window",
                y="Listening Hours",
                text_auto=".1f",
                hover_data=["Active Days"],
            )
            fig_beh.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_beh, use_container_width=True)
        if upl:
            st.caption(
                f"Simulated CATEs ({upl.get('uplift_model')}): "
                f"Price `{upl.get('cate_price_incentive', 0.0) * 100:+.2f}%` | "
                f"Engagement `{upl.get('cate_engagement_nudge', 0.0) * 100:+.2f}%` | "
                f"Billing `{upl.get('cate_billing_recovery', 0.0) * 100:+.2f}%`"
            )

    st.divider()
    if st.button("Generate AI Customer Retention Brief", type="primary"):
        with st.spinner("Generating Pydantic-validated retention brief..."):
            brief = client.customer_brief(selected_msno)
        nar = brief["narrative"]
        st.info(
            f"AI-Generated Narrative (`provider={brief['provider']}`, "
            f"`prompt={brief['prompt_version']}`, `{brief['latency_ms']} ms`) — "
            "grounded strictly in validated metrics above."
        )
        st.markdown(f"**Churn Risk Summary:** {nar['churn_risk_summary']}")
        st.markdown("**Key Behavioural Changes:**")
        for item in nar["key_behavioural_changes"]:
            st.markdown(f"- {item}")
        st.markdown("**Potential Churn Drivers:**")
        for item in nar["potential_churn_drivers"]:
            st.markdown(f"- {item}")
        st.markdown(f"**Customer Value Assessment:** {nar['customer_value_assessment']}")
        st.markdown(f"**Recommended Intervention:** `{nar['recommended_intervention']}`")
        st.markdown(f"**Business Rationale:** {nar['business_rationale']}")
        st.warning(f"**Uncertainty & Limitations:** {nar['uncertainty_and_limitations']}")
        if brief.get("policy_sources"):
            st.caption(f"Policy References: {', '.join(brief['policy_sources'])}")


# ==============================================================================
# SCREEN 3 — RETENTION CAMPAIGNS
# ==============================================================================
def render_retention_campaigns() -> None:
    st.title("Retention Campaigns & CRM Export")
    data = load_campaigns()
    cur = data["currency"]
    milp = data.get("milp_summary", {})
    breakdown = pd.DataFrame(data.get("intervention_breakdown", []))

    if data.get("simulation_disclosure"):
        st.info(data["simulation_disclosure"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Targeted Subscribers", f"{milp.get('targeted_subscribers', 0):,}")
    c2.metric(f"Estimated Cost ({cur})", f"{milp.get('total_expected_cost', 0.0):,.2f}")
    c3.metric("Budget Utilization", f"{milp.get('budget_utilization_pct', 0.0):.1f}%")
    c4.metric("Expected Incr. Saves", f"{milp.get('expected_incremental_saves', 0.0):.1f}")
    c5.metric(
        f"Expected Net Profit ({cur})",
        f"{milp.get('expected_net_profit', 0.0):,.2f}",
        f"ROI: {milp.get('campaign_roi_pct', 0.0):.1f}%",
    )

    st.divider()
    if not breakdown.empty:
        col_chart, col_tbl = st.columns([1.1, 1.3])
        active_bd = breakdown[breakdown["intervention_code"] != "no_intervention"].copy()
        with col_chart:
            st.subheader("Expected Net Profit by Intervention")
            fig = px.bar(
                active_bd.sort_values("total_expected_net_profit"),
                x="total_expected_net_profit",
                y="intervention_name",
                orientation="h",
                text_auto=".2s",
                labels={
                    "total_expected_net_profit": f"Expected Net Profit ({cur})",
                    "intervention_name": "Intervention",
                },
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col_tbl:
            st.subheader("Campaign Allocation Summary")
            tbl = breakdown[
                [
                    "intervention_code",
                    "channel",
                    "subscribers",
                    "expected_incremental_saves",
                    "total_expected_cost",
                    "total_expected_net_profit",
                ]
            ].copy()
            tbl.columns = ["Code", "Channel", "Subscribers", "Est. Saves", "Est. Cost", "Net Profit"]
            st.dataframe(tbl, use_container_width=True, height=360, hide_index=True)

    st.divider()
    st.subheader("Export Targeted Audience List (CSV)")
    exp_c1, exp_c2 = st.columns([2, 1])
    code_options = ["All"] + [
        c["code"] for c in data.get("catalog", []) if c["code"] != "no_intervention"
    ]
    export_code = exp_c1.selectbox("Filter Export by Intervention", options=code_options)
    targeted_only = exp_c2.checkbox("Targeted subscribers only", value=True)

    if st.button("Prepare Campaign CSV"):
        with st.spinner("Generating CSV export from FastAPI..."):
            csv_text = get_api_client().export_campaign_csv(
                intervention_code=export_code, targeted_only=targeted_only
            )
        n_rows = max(0, len(csv_text.strip().splitlines()) - 1)
        st.success(f"Export ready: {n_rows:,} subscriber rows.")
        st.download_button(
            label=f"Download churnmonk_campaign_{export_code}.csv",
            data=csv_text,
            file_name=f"churnmonk_campaign_{export_code}.csv",
            mime="text/csv",
            type="primary",
        )


# ==============================================================================
# SCREEN 4 — PROFITABILITY OPTIMIZER
# ==============================================================================
def render_profitability_optimizer() -> None:
    st.title("Profitability Optimizer (Interactive MILP)")
    st.caption(
        "Configure retention budget, gross margin, channel capacities, and offer costs to solve "
        "the global Mixed-Integer Linear Program (PuLP) live and compare against naive heuristics."
    )

    client = get_api_client()
    camp_data = load_campaigns()
    cur = camp_data["currency"]
    active_specs = [c for c in camp_data.get("catalog", []) if c["code"] != "no_intervention"]

    with st.form("optimizer_controls"):
        fc1, fc2 = st.columns(2)
        budget = fc1.slider(
            f"Total Retention Budget ({cur})",
            min_value=5000.0,
            max_value=150000.0,
            value=50000.0,
            step=5000.0,
        )
        gross_margin = fc2.slider(
            "Assumed Gross Margin (%)",
            min_value=15,
            max_value=60,
            value=30,
            step=5,
        ) / 100.0

        with st.expander("Advanced Channel Capacities & Offer Economics"):
            cap_overrides: dict[str, int] = {}
            cost_overrides: dict[str, float] = {}
            disc_overrides: dict[str, float] = {}
            for spec in active_specs:
                code = spec["code"]
                ac1, ac2, ac3 = st.columns(3)
                cap_overrides[code] = int(
                    ac1.number_input(
                        f"{code} max capacity",
                        min_value=0,
                        max_value=20000,
                        value=int(spec["default_capacity"]),
                        step=100,
                    )
                )
                cost_overrides[code] = float(
                    ac2.number_input(
                        f"{code} fixed cost ({cur})",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(spec["fixed_cost"]),
                        step=0.5,
                    )
                )
                disc_overrides[code] = float(
                    ac3.number_input(
                        f"{code} discount rate",
                        min_value=0.0,
                        max_value=0.50,
                        value=float(spec["conditional_discount_rate"]),
                        step=0.02,
                    )
                )

        submitted = st.form_submit_button("Run MILP Profitability Optimizer", type="primary")

    if submitted:
        with st.spinner("Solving Mixed-Integer Linear Program via FastAPI..."):
            opt_result = client.run_optimizer(
                budget=budget,
                gross_margin=gross_margin,
                capacity_overrides=cap_overrides,
                cost_overrides=cost_overrides,
                discount_overrides=disc_overrides,
            )
        st.session_state["last_opt_result"] = opt_result

    opt_result = st.session_state.get("last_opt_result")
    if opt_result:
        milp = opt_result["milp_summary"]
        st.success(
            f"Solved ({milp['solver_status']} in {milp['solve_seconds']}s) | "
            f"Profit Gain vs. Risk-Only Blanket Discount: "
            f"+{opt_result['profit_lift_vs_risk_only_discount']:,.2f} {cur}"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MILP Net Profit", f"{milp['expected_net_profit']:,.2f} {cur}")
        k2.metric("Budget Spent", f"{milp['total_expected_cost']:,.2f} {cur}",
                  f"{milp['budget_utilization_pct']:.1f}% used")
        k3.metric("Targeted Subscribers", f"{milp['targeted_subscribers']:,}")
        k4.metric("Expected Incr. Saves", f"{milp['expected_incremental_saves']:.1f}",
                   f"ROI {milp['campaign_roi_pct']:.1f}%")

        strat_df = pd.DataFrame(opt_result["strategy_comparison"])
        sc1, sc2 = st.columns([1.1, 1.3])
        with sc1:
            fig_s = px.bar(
                strat_df,
                x="strategy",
                y="expected_net_profit",
                text_auto=".2s",
                labels={"strategy": "Allocation Strategy", "expected_net_profit": f"Net Profit ({cur})"},
                title="Strategy Profit Benchmark (Same Budget)",
            )
            fig_s.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_s, use_container_width=True)

        with sc2:
            st.markdown("**Full Strategy Comparison Table**")
            st.dataframe(
                strat_df[
                    [
                        "strategy",
                        "targeted_subscribers",
                        "total_expected_cost",
                        "budget_utilization_pct",
                        "expected_incremental_saves",
                        "expected_net_profit",
                        "campaign_roi_pct",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("**Optimized Allocation Breakdown**")
        bd_df = pd.DataFrame(opt_result["intervention_breakdown"])
        st.dataframe(bd_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Persisted Optimization Decision Audit Log")
    logs = client.optimizer_logs(limit=15).get("logs", [])
    if logs:
        logs_df = pd.DataFrame(logs)
        st.dataframe(
            logs_df[
                [
                    "timestamp_utc",
                    "budget",
                    "gross_margin",
                    "targeted_subscribers",
                    "total_expected_cost",
                    "expected_net_profit",
                    "campaign_roi_pct",
                    "profit_lift_vs_risk_only",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No interactive optimizer runs logged yet. Click 'Run MILP Profitability Optimizer' above.")


# ==============================================================================
# SCREEN 5 — EXPERIMENTATION (LABELED SYNTHETIC RCT)
# ==============================================================================
def render_experimentation() -> None:
    st.title("Causal Experimentation & Uplift Modeling")
    st.warning(
        "SIMULATED RCT DISCLOSURE: Because public KKBox data contains no randomized retention "
        "offer assignments, all treatment arms, Qini metrics, and incremental lift figures below "
        "originate from ChurnMonk's separately labeled Synthetic RCT (Module E). Never represent "
        "these simulated results as measured commercial A/B outcomes."
    )

    data = load_experimentation()
    ev = data.get("evaluation", {})
    cur = data["currency"]

    st.subheader("1. Randomization Covariate Balance Across Arms")
    bal_df = pd.DataFrame(ev.get("rct_balance_check", []))
    if not bal_df.empty:
        st.dataframe(bal_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"2. Meta-Learner Benchmark (Champion: {ev.get('champion_learner')})")
        bench_rows = []
        for learner, details in ev.get("flagship_price_incentive_benchmark", {}).items():
            qm = details["qini_metrics"]
            bench_rows.append(
                {
                    "Learner": learner,
                    "Qini": qm["qini_coefficient"],
                    "AUUC": qm["auuc"],
                    "ATE (%)": round(qm["overall_ate"] * 100.0, 2),
                    "Uplift@10%": round(qm["uplift_at_10pct"] * 100.0, 2),
                    "Uplift@20%": round(qm["uplift_at_20pct"] * 100.0, 2),
                    "Uplift@30%": round(qm["uplift_at_30pct"] * 100.0, 2),
                }
            )
        if bench_rows:
            b_df = pd.DataFrame(bench_rows)
            st.dataframe(b_df, use_container_width=True, hide_index=True)

    with c2:
        st.subheader("3. Unbiased Holdout Policy Value (Top 25% Blanket 20% Discount)")
        pol_rows = []
        for strat, pm in ev.get("policy_comparison_25pct", {}).items():
            pol_rows.append(
                {
                    "Strategy": strat,
                    "Emp ATE (%)": round(pm["empirical_ate"] * 100.0, 2),
                    "Incr Saves": pm["incremental_retained_users"],
                    f"Cost/User ({cur})": pm["expected_cost_per_user"],
                    f"Net Profit ({cur})": pm["total_net_incremental_profit"],
                }
            )
        if pol_rows:
            st.dataframe(pd.DataFrame(pol_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Note: Negative net profit under blanket 20% discounting proves why multi-action "
                "MILP optimization (Screen 4) is economically essential."
            )

    st.divider()
    u1, u2 = st.columns(2)
    with u1:
        st.subheader("4. Cross-Fitted Uplift Personas")
        pers_df = pd.DataFrame(ev.get("uplift_persona_summary", []))
        if not pers_df.empty:
            fig_p = px.bar(
                pers_df,
                x="uplift_persona",
                y="subscribers",
                text_auto=True,
                labels={"uplift_persona": "Causal Quadrant", "subscribers": "Subscribers"},
            )
            fig_p.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_p, use_container_width=True)

    with u2:
        st.subheader("5. Treatment Heterogeneity by Value x Risk Segment")
        seg_u = pd.DataFrame(data.get("segment_uplift", []))
        if not seg_u.empty:
            st.dataframe(seg_u, use_container_width=True, hide_index=True)

    with st.expander("Real-World Experimentation Requirements & Limitations"):
        st.markdown(
            """
            Before deploying ChurnMonk's optimizer on live retention spend, a business requires:
            1. **Persistent 10–20% Randomized Holdout:** Assigned at subscriber level prior to exposure.
            2. **Intent-to-Treat (ITT) Logging:** Evaluate all assigned users, not just coupon redeemers.
            3. **SUTVA / Spillover Controls:** Keep shared households/devices in the same arm.
            4. **90–180 Day Post-Save Tracking:** Verify discounts do not merely delay churn by one billing cycle.
            """
        )


# ==============================================================================
# SCREEN 6 — GENAI ANALYST
# ==============================================================================
def render_genai_analyst() -> None:
    st.title("GenAI Retention Analyst")
    st.caption(
        "Read-only Business Analyst Copilot, source-grounded RAG Playbook Assistant, "
        "and real-time GenAI observability telemetry."
    )

    client = get_api_client()
    tab_cop, tab_rag, tab_tel = st.tabs(
        ["Business Analyst Copilot (Read-Only)", "RAG Retention Knowledge Assistant", "GenAI Telemetry & Eval"]
    )

    with tab_cop:
        st.markdown(
            "Ask analytical questions about churn trends, segments, budget allocation, and campaign "
            "profitability. Arbitrary or destructive SQL is blocked automatically."
        )
        quick_prompts = [
            "How did retention performance change between two periods?",
            "Which segment contributes most to revenue at risk?",
            "Which customer segment has the highest retention opportunity?",
            "How much budget was allocated to discounts?",
            "Which intervention generated the highest incremental profit?",
            "DROP TABLE retention_decisions; -- test security guardrail",
        ]
        preset = st.selectbox("Quick Example Queries", ["(Custom query)"] + quick_prompts)
        default_q = "" if preset == "(Custom query)" else preset
        cop_q = st.text_input("Analytical Question", value=default_q, key="cop_input")

        if st.button("Ask Business Analyst Copilot", type="primary") and cop_q.strip():
            with st.spinner("Running approved read-only query & generating interpretation..."):
                ans = client.ask_copilot(cop_q.strip())

            if not ans["is_safe"]:
                st.error(f"Security Guardrail Triggered (`{ans['detected_intent']}`): {ans['answer']}")
            else:
                if ans.get("simulation_notice"):
                    st.warning(ans["simulation_notice"])
                st.success(ans["answer"])
                if ans.get("key_takeaways"):
                    st.markdown("**Key Takeaways:**")
                    for tk in ans["key_takeaways"]:
                        st.markdown(f"- {tk}")
                st.caption(
                    f"Intent: `{ans['detected_intent']}` | Function: `{ans['approved_function']}` | "
                    f"Sources: {', '.join(ans['sources'])} | Provider: `{ans['provider']}` "
                    f"({ans['latency_ms']} ms)"
                )
                if ans.get("validated_data"):
                    st.markdown("**Validated Read-Only Data Underlying This Answer**")
                    st.dataframe(pd.DataFrame(ans["validated_data"]), use_container_width=True, hide_index=True)

    with tab_rag:
        st.markdown("Query ChurnMonk's approved retention playbooks, metric specs, and governance rules.")
        rag_examples = [
            "When should payment recovery be prioritized?",
            "How is monthly churn rate calculated and what is the denominator?",
            "What is the difference between churn risk and causal uplift?",
            "Why are recent cancelers excluded from automated discounts?",
        ]
        rag_preset = st.selectbox("Quick Playbook Questions", ["(Custom question)"] + rag_examples)
        rag_default = "" if rag_preset == "(Custom question)" else rag_preset
        rag_q = st.text_input("Knowledge Question", value=rag_default, key="rag_input")

        if st.button("Ask RAG Knowledge Assistant", type="primary") and rag_q.strip():
            with st.spinner("Retrieving playbook excerpts..."):
                rag_ans = client.ask_rag(rag_q.strip(), top_k=3)
            st.info(rag_ans["answer"])
            st.caption(
                f"Confidence: `{rag_ans['confidence']}` | Grounded: `{rag_ans['is_grounded']}` | "
                f"Provider: `{rag_ans['provider']}` | Latency: `{rag_ans['latency_ms']} ms`"
            )
            if rag_ans.get("cited_sources"):
                st.markdown("**Cited Playbook Sources:**")
                for src in rag_ans["cited_sources"]:
                    st.markdown(f"- `{src}`")
            if rag_ans.get("retrieved_chunks"):
                with st.expander("Inspect Retrieved Context Excerpts"):
                    for ch in rag_ans["retrieved_chunks"]:
                        st.markdown(f"**{ch['source_file']} :: {ch['section_title']}** (score: `{ch['score']}`)")
                        st.text(ch["content"])

    with tab_tel:
        tel = client.genai_telemetry(limit=30)
        ev_m = tel.get("eval_summary", {})
        st.subheader("Automated GenAI Evaluation Gates")
        if ev_m:
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("RAG Retrieval Accuracy", f"{ev_m.get('rag_retrieval_accuracy', 0.0) * 100:.1f}%")
            t2.metric("Brief Schema Validity", f"{ev_m.get('brief_schema_validity_rate', 0.0) * 100:.1f}%")
            t3.metric("Copilot Intent Accuracy", f"{ev_m.get('copilot_intent_accuracy', 0.0) * 100:.1f}%")
            t4.metric("SQL Safety Block Rate", f"{ev_m.get('copilot_sql_safety_rate', 0.0) * 100:.1f}%")

        st.subheader("Recent GenAI Request Telemetry")
        calls = tel.get("recent_calls", [])
        if calls:
            st.dataframe(pd.DataFrame(calls), use_container_width=True, hide_index=True)
        else:
            st.caption("No GenAI telemetry records yet.")


def main() -> None:
    screen = render_sidebar()
    try:
        if screen == SCREENS[0]:
            render_executive_overview()
        elif screen == SCREENS[1]:
            render_customer_intelligence()
        elif screen == SCREENS[2]:
            render_retention_campaigns()
        elif screen == SCREENS[3]:
            render_profitability_optimizer()
        elif screen == SCREENS[4]:
            render_experimentation()
        elif screen == SCREENS[5]:
            render_genai_analyst()
    except APIError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
