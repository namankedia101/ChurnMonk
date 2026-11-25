# ChurnMonk — Causal Inference & Experimentation Design (Module E)

> **CRITICAL DISCLOSURE:** The public KKBox dataset contains historical billing, usage, and churn logs—it does **not** contain randomized retention offer assignments. All treatment assignments, retention outcomes, Qini curves, and policy profit gains in Module E originate from a **separately labeled Synthetic Randomized Controlled Trial (RCT)** (`is_simulated_rct = True`) layered on top of real subscriber feature distributions. Simulated causal gains must never be represented as observed commercial outcomes.

---

## 1. Prediction vs. Causal Uplift

- **Churn Prediction (Module B):** Estimates $P(\text{churn} \mid X)$ — _who is at risk?_
- **Uplift Modeling (Module E):** Estimates Conditional Average Treatment Effect (CATE) on retention:
  $$\tau_j(X) = P(\text{renew} \mid X, T=j) - P(\text{renew} \mid X, T=0)$$
  — _whose renewal probability actually increases because of intervention $j$?_

Subscribers fall into four causal quadrants:

1. **Persuadables** ($\tau > 0$): Churn without outreach, retain with outreach — **target aggressively**.
2. **Sure Things** ($\tau \approx 0$, low churn risk): Renew regardless — **do not subsidize**.
3. **Lost Causes** ($\tau \approx 0$, high churn risk): Churn regardless — **do not waste budget**.
4. **Sleeping Dogs** ($\tau < 0$): Outreach triggers cancellation reminders — **strictly exclude**.

---

## 2. Labeled Synthetic RCT Data-Generating Process (DGP)

Subscribers are randomly assigned (independent of covariates $X$) into four arms:

- `control` (34%): No intervention.
- `price_incentive` (22%): Discounts / downgrade / VIP save offers.
  - Positive uplift (`+0.14` to `+0.21`) for active mid/high-risk manual-renewers (`0.10 <= p_churn <= 0.45`, `active_days_30d >= 4`, `cancel_count_30d == 0`).
  - Near-zero uplift for deeply disengaged `Lost Causes`.
  - Small negative uplift (`-0.045`, Sleeping Dog effect) on low-risk auto-renewers (`p_churn < 0.07`).
- `engagement_nudge` (22%): Personalized discovery & re-engagement prompts.
  - Positive uplift (`+0.11` to `+0.17`) for reachable subscribers showing 14-day listening decay (`engagement_velocity_14d < 0.85`) or narrow track diversity (`unique_songs_30d < 70`).
- `billing_recovery` (22%): Payment failure and manual-renewal friction recovery.
  - Positive uplift (`+0.11` to `+0.22`) for subscribers with recent zero-payment friction (`zero_pay_count_90d > 0`) or engaged manual-renewers.

---

## 3. Meta-Learner Architecture & Trade-Offs

To ensure clean CPU execution on Python 3.12 Windows without brittle Cython/NumPy 2.x build failures (common in `causalml`/`econml`), ChurnMonk implements native, transparent meta-learners over regularized `LightGBM` (`max_depth=3`, `min_child_samples=80`) and `Ridge`:

- **S-Learner:** Single outcome model $\hat{\mu}(X, T)$. Low variance, but can under-split on treatment $T$ when baseline risk dominates.
- **T-Learner:** Separate treated/control outcome models $\hat{\mu}_1(X) - \hat{\mu}_0(X)$. Flexible, higher variance on smaller arms.
- **X-Learner (Künzel et al., 2019):** Stage-1 outcome models + Stage-2 Ridge regression on imputed counterfactual treatment effects, blended by propensity. Excels under unbalanced arm sizes and noisy binary outcomes.

All final subscriber CATEs passed to Phase 6 (`uplift_scores.parquet`) use **3-fold out-of-fold cross-fitting** so in-sample overfitting never inflates budget optimization estimates.

---

## 4. What a Real Business Needs for Live Causal Deployment

Before running ChurnMonk's optimizer on real customer spend, a subscription business must collect:

1. **Persistent Randomized Holdout Group (10–20%):** Assigned at subscriber level _before_ campaign exposure and logged immutably with timestamps (`experiment_id`, `arm`, `assigned_at`, `exposed_at`).
2. **Intent-to-Treat (ITT) Tracking:** Evaluate on all _assigned_ users (not only email openers or coupon redeemers) to avoid severe selection bias.
3. **SUTVA / Spillover Controls:** Prevent family-plan members or multi-device accounts from splitting across treatment and control.
4. **Long-Horizon Cannibalization Tracking:** Measure 90–180 day post-offer survival to verify discounted saves do not simply defer churn by 30 days.
