# ChurnMonk — System Architecture

## 1. High-Level Architecture

```text
+-------------------------------------------------------------------------+
|                       DATA & STORAGE LAYER                              |
|  Raw KKBox CSVs (local only) / Synthetic Generator (public demo)        |
|        |  DuckDB out-of-core SQL + Pandera contract validation          |
|        v                                                                |
|  Processed Parquet Lake (data/processed/)                               |
|        |  Materialized read-only analytical marts                       |
|        v                                                                |
|  DuckDB Analytical Store (ANSI SQL -> PostgreSQL-ready adapter)         |
+------------------------------------+------------------------------------+
                                     |
        +----------------------------+----------------------------+
        v                            v                            v
+---------------------+   +-----------------------+   +-----------------------+
| ANALYTICS & ML CORE |   | CAUSAL & OPTIMIZER    |   | GENAI LAYER           |
| - Cohort & KPI SQL  |   | - Synthetic RCT Gen   |   | - Pluggable LLMClient |
| - Temporal Features |   | - S/T/X-Learner CATE  |   | - Chroma RAG + Docs   |
| - Calibrated XGB/LGB|   | - 8-Action Catalog    |   | - Pydantic Briefs     |
| - SHAP Explainer    |   | - PuLP MILP Solver    |   | - Safe Copilot Router |
| - Survival CLV      |   | (MLflow Tracking)     |   | - Token/Cost Logger   |
+----------+----------+   +-----------+-----------+   +-----------+-----------+
           |                          |                           |
           +--------------------------+---------------------------+
                                      v
+-------------------------------------------------------------------------+
|                     APPLICATION & SERVING LAYER                         |
|  FastAPI Backend (src/churnmonk/api/) — Pydantic I/O, read-only DB      |
|        ^                                                                |
|        |  HTTP / JSON                                                   |
|        v                                                                |
|  Streamlit BI App (app/) — 6 Business Screens + CSV Export              |
+-------------------------------------------------------------------------+
```
