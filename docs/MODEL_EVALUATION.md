# ChurnMonk — Model Evaluation Report (Module B)

**Model Version:** `v1_20261125_111432`  
**Prediction Horizon:** 30 days post-expiration  
**Dataset Scope:** Synthetic KKBox-schema development lake (`20,000` train / `17,109` out-of-time validation). _Replace/re-run on real local KKBox CSVs via `scripts/ingest_data.py --source raw` when full archive is loaded._

---

## 1. Validation & Leakage Prevention Protocol

- **Temporal Out-of-Time Split:**
  - `train_fit` (`16,000` rows, `as_of_date = 2017-02-28`): Preprocessing + model fitting.
  - `train_cal` (`4,000` rows, `as_of_date = 2017-02-28`): Platt sigmoid calibration + F1 threshold tuning.
  - `oot_val` (`17,109` rows, `as_of_date = 2017-03-31`): Strictly untouched forward test cohort.
- **Automated Leakage Gates:** `features/builder.py` enforces `event_date <= as_of_date` across all transaction and listening joins (`0` violations) and passes a counterfactual future-mutation unit test (`tests/test_features.py`).

---

## 2. Out-of-Time Model Benchmark (`oot_val`, Base Churn Rate = 9.29%)

| Model                              |   PR-AUC   |  ROC-AUC   | Lift@10%  |  Prec@10%  |  Rec@10%   | Brier (Raw → Cal) | ECE (10-bin) |
| :--------------------------------- | :--------: | :--------: | :-------: | :--------: | :--------: | :---------------: | :----------: |
| **Logistic Regression (Champion)** | **0.2726** | **0.7440** | **3.38x** | **0.3139** | **0.3377** |  0.0766 → 0.0766  |    0.0151    |
| Random Forest                      |   0.2690   |   0.7364   |   3.36x   |   0.3121   |   0.3358   |  0.0765 → 0.0766  |    0.0072    |
| XGBoost                            |   0.2685   |   0.7390   |   3.30x   |   0.3063   |   0.3296   |  0.0768 → 0.0767  |    0.0094    |
| LightGBM                           |   0.2591   |   0.7337   |   3.28x   |   0.3045   |   0.3277   |  0.0773 → 0.0771  |    0.0092    |

**Champion Selection Rationale:**

- Selected by **out-of-time PR-AUC** (appropriate under ~9.3% class imbalance; accuracy is ignored because predicting all zeros achieves 90.7% accuracy with zero business value).
- Targeting the top 10% highest-risk subscribers captures **33.8% of all monthly churners** (`3.38x` lift over random outreach).
- Logistic Regression edged out tree ensembles on this additive synthetic DGP; automated champion selection ensures non-linear models (`XGBoost`/`LightGBM`) are automatically promoted if they win on real KKBox data.

---

## 3. Out-of-Time Calibration by Business Risk Tier

| Risk Tier    | Probability Rule | Subscribers | Avg Predicted Churn | Actual Churn Rate |
| :----------- | :--------------: | :---------: | :-----------------: | :---------------: |
| **Critical** |     `>= 35%`     |     426     |       49.38%        |      45.07%       |
| **High**     |   `20% – 35%`    |    1,024    |       25.50%        |      28.12%       |
| **Medium**   |   `10% – 20%`    |    2,331    |       14.13%        |      15.92%       |
| **Low**      |     `< 10%`      |   13,328    |        4.25%        |       5.54%       |

---

## 4. Top Global Churn Drivers (Aggregated SHAP)

1. `unique_songs_30d` (`mean|SHAP| = 0.3648`)
2. `tenure_days` (`0.2961`)
3. `listening_hours_30d` (`0.2683`)
4. `total_plays_30d` (`0.2586`)
5. `auto_renew_rate_90d` (`0.2433`)
6. `latest_is_auto_renew` (`0.2433`)
7. `avg_completion_rate_30d` (`0.2306`)
8. `active_days_30d` (`0.2117`)
