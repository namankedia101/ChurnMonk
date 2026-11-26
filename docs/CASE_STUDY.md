# ChurnMonk — Portfolio Case Study, Resume Bullets & Demo Script

## 1. Resume Bullet Points (Copy-Ready for DS / Applied Scientist / MLE Roles)

- **ChurnMonk — End-to-End Subscription Retention & Profitability Intelligence Platform (Python, DuckDB, LightGBM/XGBoost, PuLP, FastAPI, Streamlit, Docker):**
  - Engineered an out-of-core DuckDB + Parquet analytical lake and 44-feature point-in-time feature store enforcing zero temporal leakage (verified via counterfactual future-mutation tests), cutting feature materialization to <2s on CPU-only hardware.
  - Built a calibrated 30-day churn prediction engine (`PR-AUC 0.2726`, `Lift@10% 3.38x`, monotonic tier calibration, aggregated SHAP attribution) integrated with a 12-month discounted forward CLV engine separating sunk historical revenue from `362k NTD` Contribution Profit at Risk.
  - Designed a labeled 4-arm Synthetic RCT and cross-fitted S/T/X-Learner uplift pipeline (`X-Learner Qini 0.00961`) feeding a PuLP MILP budget optimizer across 8 interventions, generating `+79.1k NTD` simulated net profit lift over risk-only blanket discounting while cutting spend by 36.6%.
  - Architected a source-grounded GenAI layer (pluggable LLM client, RAG playbook assistant, Pydantic retention briefs, and read-only Business Analyst Copilot blocking 100% of destructive SQL attempts) served via FastAPI + 6-screen Streamlit BI app with PSI/KS drift monitoring, Docker Compose, and GitHub Actions CI (`37/37` tests passing).

---

## 2. LinkedIn Project Launch Post (Draft)

> Most churn ML projects stop at `model.predict_proba()`.
>
> In real subscription businesses, knowing _who_ will churn doesn't tell you _who to spend money on_. Give every high-risk user a 20% discount and you bleed margin subsidizing **Sure Things**, wasting spend on **Lost Causes**, and reminding **Sleeping Dogs** to cancel.
>
> So I built **ChurnMonk** — an end-to-end Subscription Retention & Profitability Intelligence Platform engineered from raw ingestion to Dockerized deployment:
>
> 1. **Out-of-Core Data & Analytics (DuckDB + Parquet):** 6 executive KPI/cohort marts + a 44-feature point-in-time store with automated counterfactual leakage tests.
> 2. **Calibrated Churn + Survival CLV:** Out-of-time benchmark (Logistic Regression, RF, XGBoost, LightGBM), Platt calibration, SHAP drivers, and 12-month forward CLV (never confusing sunk historical billing with CLV).
> 3. **Causal Uplift (Explicitly Labeled Synthetic RCT):** S/T/X-Learner CATE estimation (`X-Learner` champion) separating Persuadables from Sleeping Dogs.
> 4. **PuLP MILP Budget Optimizer:** Global optimization over 8 interventions with fixed + conditional redemption costs, channel caps, and mutual exclusivity. In simulation, MILP generated **+79k NTD more net profit** than risk-only blanket discounting while spending **37% less budget**.
> 5. **Guardrailed GenAI + Production Stack:** Pydantic customer retention briefs, cited RAG playbooks, a read-only Analyst Copilot that blocks raw/destructive SQL, FastAPI backend, 6-screen Streamlit BI app, PSI/KS drift monitoring, Docker Compose, and GitHub Actions CI (`37` passing tests).
>
> Full architecture, evaluation reports, and reproducible synthetic demo on GitHub: `<link>`
> #DataScience #MachineLearning #CausalInference #OperationsResearch #GenAI #MLOps

---

## 3. 3-Minute Demo Video Walkthrough Script

- **0:00–0:25 (The Hook — Screen 1 Executive Overview):** Show headline KPIs (`9.29%` churn, `362k NTD` contribution profit at risk, `90.7k NTD` MILP net profit vs. risk-only baseline). State the core thesis: _"Predicting churn is step 1; optimizing retention profit under budget constraints is the actual business problem."_
- **0:25–0:55 (Screen 2 Customer Intelligence):** Filter to `Persuadable`, select a high-risk subscriber, hover over the SHAP risk driver chart, and click **Generate AI Customer Retention Brief**—pointing out how validated metrics are physically separated from AI prose and include explicit simulation disclosures.
- **0:55–1:30 (Screen 4 Profitability Optimizer — The Differentiator):** Adjust the retention budget slider from `50,000` to `25,000 NTD`, click **Run MILP Profitability Optimizer**, watch PuLP solve live in ~2 seconds, highlight the 4-strategy profit bar chart (MILP crushing Risk-Only Blanket Discount), and scroll down to show the immutable Decision Audit Log.
- **1:30–2:00 (Screen 3 Campaigns & Screen 5 Experimentation):** Show the CRM CSV export button on Screen 3, then switch to Screen 5 to highlight the transparent **Simulated RCT Warning Banner**, covariate balance check, and S/T/X-Learner Qini comparison.
- **2:00–2:40 (Screen 6 GenAI Analyst):** Ask the Business Analyst Copilot _"How much budget was allocated to discounts?"_ (showing the underlying read-only DuckDB table), then trigger the `DROP TABLE` preset to demonstrate the SQL security guardrail blocking it live, followed by a cited RAG playbook answer.
- **2:40–3:00 (Engineering Proof):** Briefly flash the FastAPI `/docs` Swagger screen, `pytest` (`37 passed`), and `docker-compose.yml`.
