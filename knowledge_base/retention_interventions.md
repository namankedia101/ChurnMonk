# ChurnMonk Retention Intervention Playbook

## 1. Core Targeting Philosophy

ChurnMonk never assigns discounts solely because a subscriber has high churn probability. Every intervention must pass eligibility guardrails and generate strictly positive expected net incremental contribution profit after accounting for both fixed delivery cost and conditional redemption cost.

## 2. Payment Recovery Outreach (`payment_recovery`)

- **Channel:** SMS / Billing Alert
- **Default Cost:** 3.0 NTD fixed, 0% discount
- **When to Prioritize:** Prioritize payment recovery whenever a subscriber shows recent zero-payment or failed billing events (`zero_pay_count_90d > 0`), or is an active manual-renew subscriber (`is_auto_renew = 0`, `active_days_30d >= 5`) approaching expiration with churn risk >= 8%.
- **Why It Works:** Billing failures cause involuntary churn among subscribers who still want the product; fixing payment friction yields high incremental retention without discounting.

## 3. Personalized Content Discovery (`personalized_discovery`)

- **Channel:** In-App / Push Curated Playlist
- **Default Cost:** 1.5 NTD fixed, 0% discount
- **When to Prioritize:** Active subscribers (`active_days_30d >= 2`) exhibiting declining 14-day listening velocity (`engagement_velocity_14d < 0.95`) or narrow catalog exploration (`unique_songs_30d < 90`).

## 4. Re-Engagement Notification & Automated Reactivation

- **Re-Engagement Notification (`reengagement_notification`):** Low-cost (`0.4 NTD`) behavioral push/email for lightly slipping active users (`churn_probability >= 5%`).
- **Automated Reactivation (`automated_reactivation`):** Multi-touch win-back email (`1.2 NTD`) for dormant or low-frequency users (`active_days_30d <= 7` or `days_since_last_listen >= 6`).

## 5. Price & Plan Interventions

- **Subscription Downgrade (`subscription_downgrade`):** Offered to higher-MRR subscribers (`MRR >= 140 NTD`, churn risk >= 10%, no active cancellation) to preserve recurring tenure at an 8% lower effective monthly rate.
- **Targeted Renewal Discount (`targeted_discount`):** 12% conditional single-cycle discount (`2.0 NTD` fixed) reserved strictly for active, positively persuadable subscribers (`active_days_30d >= 3`, no active cancel).
- **VIP Special Retention Offer (`special_retention_offer`):** High-touch 18% conditional credit (`6.0 NTD` fixed, capped at 600 subscribers) reserved for high-CLV persuadables (`retained_clv >= 260 NTD`).

## 6. No Intervention (`no_intervention`)

- Optimal default for **Sure Things** (renew anyway), **Lost Causes** (churn regardless), **Sleeping Dogs** (negative uplift where outreach reminds passive auto-renewers to cancel), and any negative-ROI candidate.
