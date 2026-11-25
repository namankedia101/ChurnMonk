# ChurnMonk — Project Charter

## 1. Executive Summary

**ChurnMonk** is an end-to-end Subscription Retention & Profitability Intelligence Platform modeled on digital music and media subscription businesses (e.g., Spotify, YouTube Music, KKBox), architected for modular commercial adaptation across SaaS, EdTech, and consumer subscription verticals.

Rather than treating retention as a standalone churn-classification exercise, ChurnMonk reframes subscriber retention as a **budget-constrained economic optimization problem** linking behavioral analytics, calibrated churn prediction, forward customer lifetime value (CLV), causal uplift modeling, integer optimization, and source-grounded GenAI decision support.

## 2. Core Business Problem

Naive retention campaigns target subscribers solely by churn probability, wasting margin on two segments:

1. **Sure Things:** High-value subscribers who would renew without an incentive.
2. **Lost Causes:** Disengaged subscribers who churn regardless of promotional offers.

ChurnMonk answers six operational decisions in one system:

- Who is likely to churn within the next 30 days, and why?
- What is each subscriber's forward economic value (contribution profit, not sunk historical revenue)?
- Which intervention matches each subscriber's churn driver?
- Who will _incrementally_ respond to an intervention (uplift vs. raw risk)?
- How should a fixed retention budget and channel capacity be allocated to maximize net profit?
- How can non-technical business stakeholders inspect, question, and act on these recommendations?

## 3. Primary & Secondary Objectives

- **Primary North-Star Metric:** Maximize **Net Incremental Contribution Profit** from retention interventions.
- **Secondary Objectives:**
  - Reduce preventable subscriber churn.
  - Protect forward CLV and reduce unnecessary discount leakage.
  - Provide transparent, auditable, source-grounded AI decision briefs and analytical Q&A.

## 4. Scope Boundaries

### In Scope (v1.0)

- Local-first analytical lake using DuckDB and Parquet (ANSI SQL portable to PostgreSQL).
- Leak-free temporal 30-day churn prediction (Logistic Regression baseline, XGBoost/LightGBM, probability calibration, SHAP).
- Forward survival-based CLV and Revenue at Risk modeling with configurable unit economics.
- Separately labeled **Synthetic RCT** for causal uplift training (S/T/X-Learners) and Qini/AUUC evaluation.
- Budget- and capacity-constrained MILP (PuLP) and greedy retention optimizer.
- Guarded GenAI layer: Pydantic-validated customer retention briefs, RAG playbook assistant, and safe read-only analyst copilot.
- FastAPI backend + 6-screen Streamlit BI application + Docker + GitHub Actions CI.
- Fully synthetic data generator for public deployment and commercial demos.

### Out of Scope (v1.0)

- Sub-second streaming ingestion (Kafka/Flink).
- Live write-back integrations to external CRMs (Braze, HubSpot, Salesforce).
- Multi-tenant authentication/RBAC.
- Presenting simulated causal uplift as empirically observed client revenue.

## 5. Data Governance & Licensing Guardrails

- The public KKBox dataset is used **strictly for local educational and portfolio development** under Kaggle competition terms.
- Raw KKBox files are Git-ignored, never redistributed, and never bundled into deployed public demos or commercial engagements.
- Public demos run exclusively on ChurnMonk's reproducible synthetic subscriber dataset.
