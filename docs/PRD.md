# ChurnMonk — Product Requirements Document (PRD)

## 1. Target Personas & Use Cases

| Persona                         | Core Goal                                  | Key Workflows                                                                                                                             |
| :------------------------------ | :----------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| **VP / Head of Retention**      | Protect MRR and justify retention ROI      | Track churn, renewal rate, and Revenue at Risk; set budget caps; compare optimized allocation vs. heuristic baselines.                    |
| **CRM / Lifecycle Manager**     | Run targeted, non-wasteful campaigns       | Adjust budget, channel capacities, and offer costs; run optimizer; export target CSVs; generate customer briefs for VIP escalations.      |
| **Product / Retention Analyst** | Diagnose churn drivers and validate policy | Explore cohort retention curves, listening decay, SHAP drivers, uplift curves (Qini/AUUC), and query metrics/playbooks via GenAI Copilot. |

## 2. Functional Modules

### Module A — Customer Analytics & Data Intelligence

- Canonical subscriber, transaction, and daily listening tables in DuckDB/Parquet.
- Cohort retention matrices, monthly churn/renewal trends, listening frequency/duration decay, payment failure & auto-renew diagnostics, and subscription economics.

### Module B — Churn Prediction Engine

- 30-day churn probability model trained with strict temporal splits (no future leakage).
- Models: Logistic Regression baseline, Random Forest, XGBoost, LightGBM.
- Probability calibration (Platt/Isotonic) and SHAP explanations.
- Evaluation: PR-AUC, ROC-AUC, Brier score / calibration curve, Precision@K, Recall@K, Lift@K.

### Module C — CLV & Revenue Intelligence

- Explicit distinction between historical revenue, forward expected revenue, contribution margin, and forward CLV.
- Revenue at Risk and Value × Risk customer segmentation.

### Module D — Retention Intervention Intelligence

- Structured catalog of 8 interventions: payment recovery, personalized discovery, re-engagement notification, subscription downgrade, targeted discount, special retention offer, automated reactivation, and no action.
- Explicit eligibility rules, fixed delivery costs, and conditional redemption costs.

### Module E — Uplift Modeling & Causal Inference

- Separately labeled synthetic RCT built over real subscriber behavioral profiles (since KKBox lacks randomized treatment logs).
- S-Learner, T-Learner, and X-Learner CATE estimators evaluated via Qini coefficient, AUUC, Uplift@K, and expected policy value.
- Persistent UI and report labeling separating simulated causal results from observed historical data.

### Module F — Retention Budget & Profitability Optimizer

- Mixed-Integer Linear Programming (PuLP) and greedy baseline solvers maximizing Net Incremental Contribution Profit subject to total budget, channel capacities, and mutual exclusivity (at most one intervention per customer).
- Strategy benchmark comparing Random, High-Risk-Only, and Uplift-Optimized allocation.

### Module G — GenAI Decision Layer

1. **Customer Retention Brief Generator:** Pydantic-validated JSON narrative grounded strictly in model outputs, SHAP values, CLV, and policy rules.
2. **RAG Retention Knowledge Assistant:** Vector retrieval over curated internal markdown playbooks and metric definitions with inline citations.
3. **Business Analyst Copilot:** Intent router invoking whitelisted, read-only analytical functions (no unrestricted SQL execution).
4. **Reliability & Observability:** Schema validation, prompt versioning, latency/token/cost logging, and groundedness evaluation.

### Module H — Application & BI Consumption

- FastAPI REST backend serving analytics, ML predictions, optimization runs, and GenAI endpoints.
- Streamlit 6-screen interface:
  1. Executive Overview
  2. Customer Intelligence
  3. Retention Campaigns (with CSV export)
  4. Profitability Optimizer
  5. Experimentation (with explicit Simulated RCT banner)
  6. GenAI Analyst

## 3. Core KPI Definitions

| KPI                                     | Definition                                                                               | Denominator / Window                                                              |
| :-------------------------------------- | :--------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------- | ---------------------------------- |
| **Net Incremental Contribution Profit** | Sum over selected (i, j) of `[CATE(i,j) \* CLV_retained(i) - (fixed_cost(j) + P(renew    | j) \* cond_cost(i,j))]`                                                           | Targeted cohort per campaign cycle |
| **Monthly Churn Rate**                  | `Churned_Expiring / Eligible_Expiring`                                                   | Subscribers whose membership expires in month `t` and do not renew within 30 days |
| **Renewal Rate**                        | `1 - Monthly Churn Rate`                                                                 | Same expiring cohort denominator                                                  |
| **MRR**                                 | Sum of `actual_amount_paid / (payment_plan_days / 30)`                                   | Active paid subscribers at snapshot date `t`                                      |
| **ARPU**                                | `MRR / Active_Paid_Subscribers`                                                          | Active paid subscribers at snapshot date `t`                                      |
| **Forward CLV**                         | Discounted sum over `H=12` months of `ARPU * gross_margin * (1 - p_churn)^k / (1 + d)^k` | Subscriber-level forward projection (excludes historical revenue)                 |
| **Revenue at Risk (RaR)**               | Sum of `p_churn_i * CLV_i`                                                               | Eligible expiring cohort at snapshot `t`                                          |

## 4. Non-Functional Requirements

- Runs locally on CPU-only Windows hardware (12 GB RAM, DuckDB capped at 4 GB).
- Zero hardcoded paths; YAML configs + `.env` secrets; pluggable LLM provider.
- Automated `pytest` suite covering config, data contracts, temporal leakage, optimizer constraints, and GenAI schema validity.
