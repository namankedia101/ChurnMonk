# ChurnMonk — GenAI Architecture, Grounding & Evaluation Design (Module G)

## 1. Design Principle: Decision Support, Never Fabricated Predictions

GenAI in ChurnMonk is strictly an interpretation and knowledge-retrieval layer sitting on top of statistically validated ML, CLV, and MILP outputs. Every GenAI response physically separates **validated analytical metrics** from **AI-generated narrative prose**, logs observability telemetry, and enforces Pydantic output schemas.

## 2. Pluggable LLM Infrastructure (`src/churnmonk/genai/client.py`)

- **Configurable Providers:** `gemini` (`gemini-2.5-flash`), `openai`, `groq`, and deterministic grounded `mock` fallback (used in CI and offline runs).
- **Secret Isolation:** API keys load exclusively from Git-ignored `.env` as Pydantic `SecretStr`.
- **Reliability & Telemetry:** Exponential-backoff retry on transient HTTP errors, prompt version tagging (`rag_assistant_v1.0`, `customer_brief_v1.0`, `analyst_copilot_v1.0`), and per-request JSONL telemetry (`artifacts/genai_telemetry.jsonl`) logging tokens, latency (ms), provider, fallback status, and estimated USD cost.

## 3. Subsystem Architectures

### A. Customer Retention Brief Generator (`src/churnmonk/genai/briefs.py`)

- **Input:** Read-only DuckDB join across `retention_decisions`, `clv_intelligence`, `churn_predictions` (including top-3 SHAP drivers), and `features`, augmented with top-2 RAG policy excerpts.
- **Output:** `CustomerRetentionBrief` containing `validated_metrics` + Pydantic-validated `BriefNarrative` (`churn_risk_summary`, `key_behavioural_changes`, `potential_churn_drivers`, `customer_value_assessment`, `recommended_intervention`, `business_rationale`, `uncertainty_and_limitations`).

### B. RAG Retention Knowledge Assistant (`src/churnmonk/genai/rag.py`)

- **Corpus (`knowledge_base/`):** 4 curated playbooks covering retention interventions, standardized KPI formulas, causal uplift/experimentation guidelines, and discount governance policies.
- **Pipeline:** Heading-aware Markdown chunking (`21` chunks) → L2-normalized TF-IDF vector index (`artifacts/rag_index.joblib`, CPU-native, zero PyTorch bloat) → cosine retrieval with `min_relevance_score = 0.08` out-of-scope refusal → JSON generation + citation validation.

### C. Safe Read-Only Business Analyst Copilot (`src/churnmonk/genai/copilot.py`)

- **3-Layer Guardrail:**
  1. Regex safety filter blocking destructive/raw SQL (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `UNION SELECT`, comment injection).
  2. Deterministic intent router invoking only 6 whitelisted analytical queries over a **read-only DuckDB connection** (`read_only=True`), delegating policy questions to RAG.
  3. Grounded summarization over returned JSON rows with explicit `simulation_notice` whenever Synthetic RCT uplift or MILP tables are referenced.

## 4. Automated Evaluation Harness (`src/churnmonk/genai/evaluation.py`)

Tracks 6 release gates written to `artifacts/genai_evaluation.json`:

- RAG retrieval accuracy & out-of-scope refusal rate
- Citation groundedness rate
- Brief Pydantic schema validity rate (target: 100%)
- Brief metric grounding & Synthetic RCT disclosure rate
- Copilot intent routing accuracy
- Destructive SQL block rate (target: 100%)
- Average latency (ms) and estimated USD cost per evaluation run
