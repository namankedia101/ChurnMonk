# ChurnMonk — Data Dictionary & Leakage Audit

**Canonical Schema Basis:** KKBox Music Subscription Churn Schema (`train`, `train_v2`, `members_v3`, `transactions`, `transactions_v2`, `user_logs`, `user_logs_v2`).  
**Processed Storage:** Compressed Parquet files (`data/processed/*.parquet`) registered as views in `data/processed/churnmonk.duckdb`.  
**Data Governance:** Real KKBox CSVs live strictly in Git-ignored `data/raw/` for local educational/research use. Public demos and CI tests run on the schema-identical synthetic generator in `data/synthetic/`.

---

## 1. Temporal Structure & Leakage Guardrails

| Split     | Source Label File | Feature Cutoff (`as_of_date`) | Prediction Target Window             | Leakage Rule                                                                  |
| :-------- | :---------------- | :---------------------------- | :----------------------------------- | :---------------------------------------------------------------------------- |
| `train`   | `train.csv`       | `2017-02-28`                  | March 2017 (30 days post-expiration) | All transaction & listening features MUST satisfy `event_date <= 2017-02-28`. |
| `oot_val` | `train_v2.csv`    | `2017-03-31`                  | April 2017 (30 days post-expiration) | All transaction & listening features MUST satisfy `event_date <= 2017-03-31`. |

**Critical Leakage Traps Explicitly Blocked:**

1. Never join `transactions_v2` (`2017-03-*`) or `user_logs_v2` (`2017-03-*`) when building features for `as_of_date = 2017-02-28`.
2. Never aggregate `is_cancel` or `membership_expire_date` from renewal transactions recorded after `as_of_date`.
3. Never fit scalers, imputers, or target encoders on `oot_val`; fit strictly on `train`.

---

## 2. Table: `labels` (`labels.parquet`)

| Field          | Cleaned Type | Source               | Business Meaning                                                             | Available at Prediction Time? | Modeling Role                     |
| :------------- | :----------- | :------------------- | :--------------------------------------------------------------------------- | :---------------------------- | :-------------------------------- |
| `msno`         | `VARCHAR`    | `train` / `train_v2` | Unique anonymized subscriber identifier                                      | Yes                           | Join key (excluded from features) |
| `is_churn`     | `INTEGER`    | `train` / `train_v2` | `1` if subscriber fails to renew within 30 days of expiration; `0` otherwise | **No (Target)**               | Binary supervised target          |
| `as_of_date`   | `DATE`       | Derived              | Strict feature observation cutoff (`2017-02-28` or `2017-03-31`)             | Yes                           | Temporal cutoff anchor            |
| `split`        | `VARCHAR`    | Derived              | Temporal split label (`train` vs. `oot_val`)                                 | Yes                           | Out-of-time split key             |
| `cohort_label` | `VARCHAR`    | Derived              | Monthly churn cohort tag (`2017-03_churn`, `2017-04_churn`)                  | Yes                           | Reporting / slicing               |

---

## 3. Table: `members` (`members.parquet`)

| Field               | Cleaned Type | Source       | Observed Quirks & Cleaning Rule                                           | Available at Prediction Time? | Suitable for Modeling?       |
| :------------------ | :----------- | :----------- | :------------------------------------------------------------------------ | :---------------------------- | :--------------------------- |
| `msno`              | `VARCHAR`    | `members_v3` | Join key; 100% populated                                                  | Yes                           | Key only                     |
| `city`              | `INTEGER`    | `members_v3` | Encoded metropolitan area ID                                              | Yes                           | Yes (categorical)            |
| `bd_raw`            | `INTEGER`    | `members_v3` | Contains extreme outliers (`-5`, `0`, `>100`); preserved for audit only   | Yes                           | **No** (use `age_clean`)     |
| `age_clean`         | `INTEGER`    | Derived      | `bd` retained if in `[10, 90]`, else `NULL`                               | Yes                           | Yes (with missing indicator) |
| `age_is_valid`      | `BOOLEAN`    | Derived      | Flags whether raw age passed `[10, 90]` sanity bounds                     | Yes                           | Yes                          |
| `gender_clean`      | `VARCHAR`    | `members_v3` | ~25% missing in raw data; normalized to `'male'`, `'female'`, `'unknown'` | Yes                           | Yes (categorical)            |
| `registered_via`    | `INTEGER`    | `members_v3` | Acquisition / signup channel code                                         | Yes                           | Yes (categorical)            |
| `registration_date` | `DATE`       | `members_v3` | Parsed from `YYYYMMDD`; used to compute tenure at `as_of_date`            | Yes                           | Yes (derive `tenure_days`)   |

---

## 4. Table: `transactions` (`transactions.parquet`)

| Field                    | Cleaned Type | Source                | Observed Quirks & Cleaning Rule                                                      | Available at Prediction Time?                | Suitable for Modeling?    |
| :----------------------- | :----------- | :-------------------- | :----------------------------------------------------------------------------------- | :------------------------------------------- | :------------------------ |
| `msno`                   | `VARCHAR`    | `transactions` / `v2` | Subscriber ID                                                                        | Yes (if `transaction_date <= as_of_date`)    | Key                       |
| `payment_method_id`      | `INTEGER`    | `transactions` / `v2` | Payment rail / billing channel code                                                  | Yes (cutoff-filtered)                        | Yes                       |
| `payment_plan_days`      | `INTEGER`    | `transactions` / `v2` | Raw plan length; contains occasional `0` values                                      | Yes (cutoff-filtered)                        | Use `effective_plan_days` |
| `effective_plan_days`    | `INTEGER`    | Derived               | `NULL` when `payment_plan_days <= 0` to prevent MRR divide-by-zero                   | Yes (cutoff-filtered)                        | Yes                       |
| `plan_list_price`        | `DOUBLE`     | `transactions` / `v2` | Catalog price in NTD                                                                 | Yes (cutoff-filtered)                        | Yes                       |
| `actual_amount_paid`     | `DOUBLE`     | `transactions` / `v2` | Amount actually collected (`>= 0`); `0` indicates promo trial or failed/free billing | Yes (cutoff-filtered)                        | Yes                       |
| `mrr_equivalent`         | `DOUBLE`     | Derived               | `actual_amount_paid / (payment_plan_days / 30.0)` when `plan_days > 0`               | Yes (cutoff-filtered)                        | Yes (CLV & MRR input)     |
| `is_zero_payment`        | `INTEGER`    | Derived               | `1` when `actual_amount_paid == 0`                                                   | Yes (cutoff-filtered)                        | Yes                       |
| `is_discounted_txn`      | `INTEGER`    | Derived               | `1` when `actual_amount_paid < plan_list_price`                                      | Yes (cutoff-filtered)                        | Yes                       |
| `is_auto_renew`          | `INTEGER`    | `transactions` / `v2` | `1` if recurring auto-renewal enabled; strong retention signal                       | Yes (cutoff-filtered)                        | Yes                       |
| `transaction_date`       | `DATE`       | `transactions` / `v2` | Parsed billing event date (primary temporal filter column)                           | Yes (cutoff-filtered)                        | Yes (recency / cadence)   |
| `membership_expire_date` | `DATE`       | `transactions` / `v2` | Subscription expiration date resulting from that payment                             | Yes (cutoff-filtered)                        | Yes (days to expiry)      |
| `is_cancel`              | `INTEGER`    | `transactions` / `v2` | `1` if user actively canceled in this transaction                                    | **Only if `transaction_date <= as_of_date`** | Yes (strictly filtered)   |

---

## 5. Table: `user_logs` (`user_logs.parquet`)

| Field                                              | Cleaned Type | Source             | Observed Quirks & Cleaning Rule                                               | Available at Prediction Time?     | Suitable for Modeling?       |
| :------------------------------------------------- | :----------- | :----------------- | :---------------------------------------------------------------------------- | :-------------------------------- | :--------------------------- |
| `msno`                                             | `VARCHAR`    | `user_logs` / `v2` | Subscriber ID                                                                 | Yes (if `log_date <= as_of_date`) | Key                          |
| `log_date`                                         | `DATE`       | `user_logs` / `v2` | Activity date (primary temporal filter column)                                | Yes (cutoff-filtered)             | Yes (recency / streaks)      |
| `num_25`, `num_50`, `num_75`, `num_985`, `num_100` | `INTEGER`    | `user_logs` / `v2` | Count of songs played to `<25%`, `25–50%`, `50–75%`, `75–98.5%`, and `>98.5%` | Yes (cutoff-filtered)             | Yes (engagement & skip rate) |
| `num_unq`                                          | `INTEGER`    | `user_logs` / `v2` | Count of unique songs played that day                                         | Yes (cutoff-filtered)             | Yes (discovery diversity)    |
| `total_plays`                                      | `INTEGER`    | Derived            | Sum of `num_25` through `num_100`                                             | Yes (cutoff-filtered)             | Yes                          |
| `completion_rate`                                  | `DOUBLE`     | Derived            | `num_100 / total_plays` (`NULL` if 0 plays)                                   | Yes (cutoff-filtered)             | Yes                          |
| `total_secs_raw`                                   | `DOUBLE`     | `user_logs` / `v2` | Raw listening seconds; contains negative values & >24h outliers               | Yes (cutoff-filtered)             | **No** (audit only)          |
| `total_secs_clean`                                 | `DOUBLE`     | Derived            | `NULL` if `<0`; capped at `86400` (24 hours/day)                              | Yes (cutoff-filtered)             | Yes                          |
| `secs_was_anomalous`                               | `BOOLEAN`    | Derived            | Flags whether raw `total_secs` violated `[0, 86400]`                          | Yes (cutoff-filtered)             | Diagnostic                   |
