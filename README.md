# ChurnMonk
**[Live Demo](https://churnmonk.streamlit.app)**

**End-to-End Subscription Retention & Profitability Intelligence Platform**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](src/churnmonk/api/main.py)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](app/streamlit_app.py)
[![Tests](https://img.shields.io/badge/Pytest-37%20Passing-2E8B57)](tests/)

ChurnMonk reframes subscriber churn management from naive risk flagging into a **budget-constrained economic optimization problem**. Instead of giving discounts to every high-risk subscriber (which subsidizes _Sure Things_, wastes budget on _Lost Causes_, and triggers _Sleeping Dogs_), ChurnMonk unifies behavioral analytics, calibrated 30-day churn prediction, forward CLV, causal uplift modeling, Mixed-Integer Linear Programming (MILP), and source-grounded GenAI into a single decision-support application.

---

## Core Business Problem Solved

| Question Leadership Asks                           | ChurnMonk Module                   | Output                                                                                         |
| :------------------------------------------------- | :--------------------------------- | :--------------------------------------------------------------------------------------------- |
| How healthy is our recurring subscription base?    | **Module A — Customer Analytics**  | 6 DuckDB/Parquet marts (MRR, ARPU, cohort retention, engagement decay)                         |
| Who will churn in the next 30 days, and why?       | **Module B — Churn Prediction**    | Leak-free calibrated 30-day risk scores + aggregated SHAP drivers                              |
| Which subscribers are economically worth saving?   | **Module C — CLV Intelligence**    | 12-month discounted forward CLV & Contribution Profit at Risk (excludes sunk revenue)          |
| Who responds to an offer vs. churns anyway?        | **Module E — Causal Uplift**       | S/T/X-Learner CATE estimation on a labeled 4-arm Synthetic RCT                                 |
| How do we spend a fixed budget for maximum profit? | **Modules D & F — MILP Optimizer** | PuLP integer solver maximizing Net Incremental Contribution Profit under budget & channel caps |
| How do business teams consume and trust results?   | **Module G + FastAPI + Streamlit** | Pydantic retention briefs, RAG playbooks, read-only Analyst Copilot, 6-screen BI app           |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Data["Data & Lakehouse Layer (Out-of-Core CPU)"]
        RAW["KKBox Local CSVs / Synthetic Generator"] --> DUCK["DuckDB Ingestion & Quality Contracts"]
        DUCK --> PQ["Processed Parquet Lake & DuckDB Catalog"]
    end

    subgraph Core["Intelligence & Optimization Core"]
        PQ --> MODA["Module A: KPI & Cohort Marts"]
        PQ --> FEAT["Leak-Free Point-in-Time Feature Store (44 Features)"]
        FEAT --> MODB["Module B: Calibrated Churn Engine + SHAP + MLflow"]
        MODB --> MODC["Module C: Survival Forward CLV & Sensitivity"]
        MODC --> MODE["Module E: Labeled Synthetic RCT & S/T/X Uplift"]
        MODE --> MODF["Modules D & F: 8-Action Catalog + PuLP MILP Solver"]
        FEAT --> MON["Phase 9: PSI / KS Data & Prediction Drift Monitor"]
    end

    subgraph GenAI["Grounded GenAI Layer"]
        KB["Curated Markdown Playbooks"] --> RAG["RAG Vector Index + Citations"]
        PQ --> COP["Read-Only Business Analyst Copilot (SQL Guardrail)"]
        MODF --> BRIEF["Pydantic Customer Retention Briefs"]
        RAG --> BRIEF
    end

    subgraph App["Serving & Consumption Layer"]
        MODA & MODF & BRIEF & RAG & COP --> API["FastAPI REST Backend + Decision Audit Logs"]
        API --> UI["6-Screen Streamlit BI Application + CSV Export"]
    end
```
