# ChurnMonk — Business Impact Simulation & Financial Sensitivity

> **Evidence Classification Notice:** To maintain analytical rigor, every figure below is explicitly tagged as **[Cohort Fact]** (computed directly from the KKBox-schema synthetic dataset), **[Model Estimate]** (calibrated ML / survival CLV output), or **[Simulated RCT]** (causal uplift & MILP optimization derived from Module E's labeled Synthetic RCT).

---

## 1. Financial Exposure Baseline (`oot_val`, 17,109 Expiring Subscribers)

- **[Cohort Fact]** Monthly Churn Rate: `9.29%` (`1,590` churned subscribers) | Total MRR: `2,450,153 NTD` | Direct Churned Monthly MRR: `225,819 NTD`.
- **[Cohort Fact]** Sunk Historical Billing Collected: `23,463,966 NTD` _(excluded from CLV)_.
- **[Model Estimate]** 12-Month Forward Expected CLV (`30%` gross margin, `1%` monthly discount): `5,621,716 NTD`.
- **[Model Estimate]** Contribution Profit at Risk: `362,345 NTD` (`1,207,818 NTD` gross revenue at risk).

### Margin & Horizon Sensitivity Matrix **[Model Estimate]**

|  Gross Margin  |  CLV Horizon  | Avg Forward CLV | Portfolio Contribution Profit at Risk |
| :------------: | :-----------: | :-------------: | :-----------------------------------: |
|      20%       |   12 months   |   219.05 NTD    |              241,564 NTD              |
|      30%       |   6 months    |   195.60 NTD    |              246,045 NTD              |
| **30% (Base)** | **12 months** | **328.58 NTD**  |            **362,345 NTD**            |
|      30%       |   24 months   |   497.55 NTD    |              465,591 NTD              |
|      40%       |   12 months   |   438.11 NTD    |              483,127 NTD              |

---

## 2. Why Blanket Discounting Destroys Margin **[Simulated RCT]**

In Module E's unbiased RCT holdout test, offering a blanket 20% discount (`~28 NTD` expected cost/user) to the top 25% of subscribers produced **negative net profit across every ranking strategy** (`-26,154 NTD` random; `-11,237 NTD` risk-only; `-11,053 NTD` uplift-ranked). A 28 NTD incentive requires >11% incremental lift just to break even on a 250 NTD retained-CLV user.

## 3. MILP Multi-Intervention Optimization vs. Baselines (`50,000 NTD` Budget) **[Simulated RCT]**

| Strategy                   |  Targeted  |     Spend      | Budget Used | Est. Saves |   Net Profit   |    ROI     |
| :------------------------- | :--------: | :------------: | :---------: | :--------: | :------------: | :--------: |
| **MILP Optimal (PuLP)**    | **10,859** | **31,694 NTD** |  **63.4%**  | **452.1**  | **90,738 NTD** | **286.3%** |
| Greedy Profit/Cost         |   10,778   |   11,033 NTD   |    22.1%    |   264.1    |   65,013 NTD   |   589.2%   |
| Random Eligible            |   11,345   |   34,094 NTD   |    68.2%    |   338.7    |   58,177 NTD   |   170.6%   |
| Risk-Only Blanket Discount |   2,985    |   49,992 NTD   |   100.0%    |   285.7    |   11,633 NTD   |   23.3%    |

### Key Economic Drivers of the `+79,105 NTD` Profit Lift

1. **Channel Mix Optimization:** `64.6%` of MILP net profit came from low-cost non-discount actions (`personalized_discovery`: `32,417 NTD`; `payment_recovery`: `22,373 NTD`; `automated_reactivation`: `10,253 NTD`; `reengagement_notification`: `8,165 NTD`).
2. **Surgical Discounting:** Only `389` subscribers (`2.3%` of base) received `targeted_discount`, strictly where predicted CATE averaged `+15.34%`.
3. **Sleeping-Dog & Margin Protection:** `6,250` subscribers (`36.5%` of base) received `no_intervention`, leaving `18,306 NTD` of budget unspent rather than chasing negative-ROI touches.
4. **Global Assignment Over Greedy:** Greedy grabbed cheap `0.40 NTD` push notifications first and locked out mutually exclusive higher-profit actions (`subscription_downgrade`, `targeted_discount`); MILP solved the global assignment in `<3` seconds for `+25,725 NTD` extra profit.
