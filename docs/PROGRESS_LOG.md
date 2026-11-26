# ChurnMonk — Progress Log

## Phase Status Overview

- [x] **Phase 0:** Product Definition, Architecture & Repo Bootstrap
- [x] **Phase 1:** Data Profiling, KKBox-Schema Synthetic Generator, Canonical Parquet Ingestion & Data Dictionary
- [x] **Phase 2:** Data Engineering & Customer Analytics (6 DuckDB/Parquet Marts)
- [x] **Phase 3:** Leakage-Free Feature Store & Calibrated 4-Model Churn Prediction Engine (SHAP + MLflow)
- [x] **Phase 4:** Forward CLV, Contribution at Risk & Sensitivity Analysis
- [x] **Phase 5:** Causal Inference & Uplift Modeling (Labeled 4-Arm Synthetic RCT, S/T/X-Learners, Qini/AUUC)
- [x] **Phase 6:** Retention Intervention Catalog & PuLP MILP Profitability Optimizer
- [x] **Phase 7:** Grounded GenAI Layer (Pluggable LLM Client, RAG Playbooks, Pydantic Briefs, Safe Read-Only Copilot & Eval Harness)
- [x] **Phase 8:** FastAPI Backend, Decision Audit Logs & 6-Screen Streamlit BI Application
- [x] **Phase 9:** Productionization (PSI/KS Drift Monitoring, One-Command Orchestrator, Docker Compose & GitHub Actions CI)
- [x] **Phase 10:** Portfolio Polish, Architecture Visual, Case Study & Interview Defense Pack

---

## Key Verified Benchmarks (20,000-Subscriber KKBox-Schema Synthetic Dev Lake)

- **Feature Store:** 44 point-in-time features built in `1.65s` with `0` temporal leakage violations.
- **Churn Champion (Module B):** `logistic_regression` (out-of-time `PR-AUC = 0.2726`, `ROC-AUC = 0.7440`, `Lift@10% = 3.38x`, monotonic tier calibration).
- **CLV & Revenue at Risk (Module C):** `5.62M NTD` forward expected CLV (`12m`, `30%` margin); `362,345 NTD` contribution profit at risk (strictly excluding `23.46M NTD` sunk historical billing).
- **Uplift Champion (Module E — Simulated RCT):** `x_learner` (`Qini = 0.00961`, `AUUC = 0.01553`), isolating `4,836` Persuadables and `270` Sleeping Dogs.
- **MILP Profitability Optimizer (Modules D & F, `50,000 NTD` budget):** `90,738 NTD` expected net incremental profit (`286.3%` ROI, `31,694 NTD` spent), delivering **`+79,105 NTD`** higher profit than Risk-Only Blanket Discounting (`11,633 NTD`) while leaving `6,250` subscribers untouched.
- **GenAI Evaluation (Module G):** `100%` RAG retrieval, `100%` citation groundedness, `100%` Pydantic brief schema validity, `100%` Copilot intent accuracy, and `100%` destructive-SQL block rate.
- **Monitoring & QA (Phase 9):** `37/37` automated Pytest tests passing; PSI/KS drift checks active (`Prediction PSI = 0.0453` Stable; `latest_mrr` Moderate survivorship shift flagged); Docker Compose + GitHub Actions CI configured.
