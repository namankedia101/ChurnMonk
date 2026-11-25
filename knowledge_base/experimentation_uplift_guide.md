# ChurnMonk Experimentation & Uplift Modeling Guidelines

## 1. Churn Risk vs. Causal Uplift

- **Churn Prediction (Module B)** estimates `P(churn | X)`: who is likely to leave?
- **Uplift Modeling (Module E)** estimates the Conditional Average Treatment Effect (CATE): `tau_j(X) = P(renew | X, T=j) - P(renew | X, T=0)` — whose renewal probability actually improves _because_ of intervention `j`?
- High churn risk does **not** guarantee positive uplift. Disengaged Lost Causes have high churn probability but near-zero uplift.

## 2. The Four Causal Quadrants

- **Persuadables (`CATE >= +5%`):** Churn without outreach, retain with outreach. Primary target group.
- **Sure Things (`CATE ~ 0%`, low risk):** Renew without incentives. Subsidizing them leaks margin.
- **Lost Causes (`CATE ~ 0%`, high risk):** Churn regardless of offer. Do not waste retention budget.
- **Sleeping Dogs (`CATE <= -1.5%`):** Outreach triggers cancellation reminders among passive auto-renewers. Strictly exclude.

## 3. Evaluation Metrics

- **Qini Coefficient & AUUC:** Measure cumulative incremental retention gained by ranking subscribers by predicted CATE versus random targeting on a randomized holdout set.
- **Cross-Fitting:** ChurnMonk computes 3-fold out-of-fold CATE predictions before passing scores to the MILP optimizer so in-sample overfitting never inflates budget projections.

## 4. Simulation Disclosure & Live Deployment Requirements

- Because the public KKBox dataset lacks randomized retention treatments, Module E evaluates estimators using an explicitly labeled **Synthetic RCT** (`is_simulated_rct = True`).
- Before live commercial deployment, a business must run a persistent 10–20% randomized holdout experiment, evaluate on an Intent-to-Treat (ITT) basis, enforce household/device SUTVA isolation, and monitor 90–180 day post-discount survival.
