# ChurnMonk Subscription & Retention Governance Policies

## 1. Discount Discipline & Margin Guardrails

- No blanket discounting: price incentives (`targeted_discount`, `special_retention_offer`, `subscription_downgrade`) may only be offered when expected incremental contribution profit strictly exceeds expected fixed plus conditional cost.
- Subscribers who have already submitted an active cancellation in the past 30 days (`cancel_count_30d > 0`) are excluded from automated price discounts to prevent moral-hazard gaming ("cancel to trigger a coupon").

## 2. Mutual Exclusivity & Contact Fatigue

- Each subscriber receives **at most one** active retention intervention per monthly billing cycle (`sum_j x_{i,j} <= 1` in the MILP optimizer).
- Channel capacity caps protect customer support bandwidth (e.g., VIP Special Retention Offer capped at 600 subscribers/cycle) and prevent notification fatigue.

## 3. Data Privacy, Licensing & AI Transparency

- All customer identifiers are anonymized (`msno`); no raw PII is passed to external LLM providers.
- LLM-generated retention briefs and analyst answers must remain clearly labeled as AI interpretations grounded in validated model outputs—never fabricating churn scores, CLV figures, or causal uplift estimates.
- Public KKBox data is strictly restricted to local educational research; public demos operate exclusively on synthetic subscriber data.
