# ChurnMonk

**End-to-End Subscription Retention & Profitability Intelligence Platform**

ChurnMonk reframes subscriber churn management from naive risk flagging into a budget-constrained economic optimization problem—combining behavioral analytics, calibrated 30-day churn prediction, forward CLV estimation, causal uplift modeling (labeled synthetic RCT), integer budget optimization, and grounded GenAI decision support.

## Current Status

- [x] Phase 0 (In Progress): Architecture, package bootstrap, typed configuration & tests.
- [ ] Phase 1: KKBox dataset acquisition, profiling & data dictionary.
- [ ] Phase 2–10: Analytics, Churn ML, CLV, Uplift, Optimizer, GenAI, API/UI, Productionization.

## Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```
