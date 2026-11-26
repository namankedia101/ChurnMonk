# ChurnMonk — Senior DS / MLE Technical Interview Defense Guide

## Q1: Why did Logistic Regression beat XGBoost and LightGBM on your dev dataset?

Because our synthetic KKBox-schema dataset was generated from an additive log-odds process, a regularized linear model matched the true functional form with lower variance than boosted trees. Rather than hardcoding XGBoost for resume optics, ChurnMonk benchmarks all four candidates out-of-time on PR-AUC and promotes the winner automatically—so when ingested with real non-linear client data, tree ensembles win automatically.

## Q2: How did you guarantee zero temporal leakage?

Three independent layers:

1. Strict `as_of_date` SQL cutoffs (`train = 2017-02-28`, `oot_val = 2017-03-31`) filtering every transaction and listening log to `event_date <= as_of_date`.
2. In-pipeline audit assertions verifying `max_txn_date <= as_of_date` and `max_log_date <= as_of_date` across 100% of rows.
3. A counterfactual Pytest test (`tests/test_features.py`) that mutates March billing/listening events to extreme values and asserts February training features remain bit-for-bit identical.

## Q3: Why evaluate on PR-AUC, Lift@10%, and Brier Score instead of Accuracy?

With 9.3% monthly churn, predicting zero churn for everyone gets 90.7% accuracy while saving nobody. PR-AUC evaluates minority-class ranking; Lift@10% (`3.38x`) measures operational capture under real outreach caps; and Brier/ECE calibration matters because CLV and the MILP optimizer multiply predicted probabilities directly by currency values.

## Q4: Explain the exact difference between your Churn Model and Uplift Model.

Churn prediction estimates $P(\text{churn} \mid X)$—who will leave. Uplift modeling estimates CATE $\tau_j(X) = P(\text{renew} \mid X, T=j) - P(\text{renew} \mid X, T=0)$—whose retention probability _changes because of intervention $j$_. In our Synthetic RCT, high-risk Lost Causes had near-zero CATE while low-risk auto-renewers had negative CATE (`-6.45%`, Sleeping Dogs). And we used 3-fold cross-fitting so in-sample CATE overfitting never inflates MILP profit projections.

## Q5: Why did PuLP MILP beat Greedy Profit/Cost by +25,725 NTD?

Because interventions per subscriber are mutually exclusive ($\sum_j x_{i,j} \le 1$). Greedy sorted by profit-per-NTD-spent, grabbing ultra-cheap `0.40 NTD` push notifications first (spending only 22% of budget) and locking those same persuadable subscribers out of higher absolute profit actions like `subscription_downgrade` or `targeted_discount`. MILP solved the global assignment jointly across all 31,965 eligible pairs in under 3 seconds.

## Q6: Why separate fixed cost from conditional discount cost?

Delivery costs (`0.40–6.00 NTD`) are paid on every send, whereas a 12% renewal discount is paid _only if the subscriber renews_ (`P(renew | T=j) * discount_rate * MRR`). Charging 100% of discount face value upfront biases the optimizer away from profitable high-risk offers.

## Q7: How do you prevent GenAI hallucinations and SQL injection in production?

1. **Physical Separation:** Validated numbers come from DuckDB/ML pipelines in a separate JSON block from LLM prose.
2. **Pydantic Schemas:** Customer briefs must pass strict `BriefNarrative` validation or fall back cleanly to a grounded deterministic template.
3. **Read-Only Whitelisted Copilot:** We never execute LLM-generated SQL. A regex guardrail blocks destructive SQL, and an intent router calls 6 predefined parameterized functions over a `read_only=True` DuckDB connection.

## Q8: What could break in production, and how does ChurnMonk catch it?

- _Covariate / survivorship drift_ (already observed in `latest_mrr` PSI `0.2317`) -> caught by `src/churnmonk/monitoring/drift.py` PSI & KS monitors.
- _Treatment decay / novelty fatigue_ -> in live deployments, keep a persistent 10–20% randomized holdout to re-estimate CATE quarterly and track 90–180 day post-save survival.
