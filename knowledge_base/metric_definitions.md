# ChurnMonk Standardized Business Metric Definitions

## 1. Monthly Churn Rate & Renewal Rate

- **Monthly Churn Rate:** `Churned Subscribers / Eligible Expiring Subscribers` within the 30-day post-expiration observation window. Using the expiring cohort (not total active base) avoids distortion from 90-day and 365-day multi-month contracts.
- **Renewal Rate:** `1 - Monthly Churn Rate` over the exact same expiring cohort denominator.

## 2. MRR, ARPU & Contribution Margin

- **MRR (Monthly Recurring Revenue):** Sum of `actual_amount_paid / (payment_plan_days / 30.0)` across active paid subscribers at the snapshot cutoff `as_of_date`. Normalizes monthly, quarterly, and annual plans onto a comparable 30-day baseline.
- **ARPU:** `Total MRR / Active Paid Subscribers`.
- **Contribution Margin:** `MRR * gross_margin`. ChurnMonk defaults to `30%` gross margin to reflect music-streaming royalty structures (~70% variable content cost).

## 3. Customer Lifetime Value (CLV) vs. Historical Revenue

- **Historical Customer Revenue:** Total cash already collected in past transactions. This is a sunk accounting figure and is **never** labeled as CLV.
- **Forward Expected CLV:** Discounted 12-month sum of expected future contribution margin: `sum_{k=1..12} [monthly_contrib * (1 - p_churn)^k / (1 + d)^k]` with monthly discount rate `d = 1%`.
- **Retained CLV:** Conditional 12-month forward contribution unlocked when an intervention prevents month-1 churn.
- **Contribution Profit at Risk:** `churn_probability * retained_clv`.

## 4. Primary North-Star Metric: Net Incremental Contribution Profit

- Formula: `sum_{i,j} x_{i,j} * [CATE_{i,j} * retained_clv_i - (fixed_cost_j + P(renew_i | T=j) * conditional_discount_cost_{i,j})]`.
- Distinguishes upfront outreach cost (`fixed_cost`) from redemption cost (`conditional_discount_cost`), which is paid only if the targeted subscriber actually renews.
