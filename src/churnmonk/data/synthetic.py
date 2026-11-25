"""Reproducible KKBox-schema synthetic subscription dataset generator.

Produces all 7 KKBox CSV files matching the official competition schema and
temporal cutoffs:
  - train.csv        : Feb 28, 2017 cutoff -> March 2017 churn cohort
  - train_v2.csv     : Mar 31, 2017 cutoff -> April 2017 churn cohort
  - transactions.csv : Historical transactions through 2017-02-28
  - transactions_v2.csv : March 2017 transactions (2017-03-01 .. 2017-03-31)
  - user_logs.csv    : Daily listening logs (Dec 2016 .. Feb 28, 2017)
  - user_logs_v2.csv : Daily listening logs (Mar 1 .. Mar 31, 2017)
  - members_v3.csv   : Subscriber demographics and registration dates

Designed strictly for local development, CI tests, and license-safe public demos.
Never represents real KKBox subscribers or measured commercial outcomes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("churnmonk.data.synthetic")

PLAN_CATALOG: tuple[tuple[int, int], ...] = (
    (30, 99),
    (30, 149),
    (30, 180),
    (90, 477),
    (180, 894),
    (365, 1788),
)
PLAN_PROBS: tuple[float, ...] = (0.20, 0.50, 0.12, 0.08, 0.05, 0.05)


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters governing synthetic subscriber generation."""

    n_subscribers: int = 20_000
    seed: int = 42
    base_churn_rate: float = 0.095
    log_window_days_pre: int = 60  # Jan-Feb 2017 daily logs for user_logs.csv


def _to_yyyymmdd(dates: pd.Series) -> np.ndarray:
    return dates.dt.strftime("%Y%m%d").astype(np.int64).to_numpy()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _calibrate_intercept(logits: np.ndarray, target_rate: float) -> np.ndarray:
    """Shift logit intercept via binary search so mean probability hits target_rate."""
    lo, hi = -10.0, 10.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if float(_sigmoid(logits + mid).mean()) < target_rate:
            lo = mid
        else:
            hi = mid
    return _sigmoid(logits + 0.5 * (lo + hi))


def _generate_members(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate members_v3.csv with realistic KKBox missingness and age anomalies."""
    msno = np.array([f"SYN_{i:07d}" for i in range(n)])
    city = rng.choice(
        [1, 4, 5, 6, 13, 14, 15, 22],
        size=n,
        p=[0.42, 0.08, 0.12, 0.06, 0.16, 0.04, 0.07, 0.05],
    )

    # Realistic subscriber ages plus ~5% dirty KKBox outliers (0, negative, >100)
    age = np.clip(rng.normal(29.0, 8.5, size=n).round(), 15, 72).astype(int)
    dirty_mask = rng.random(n) < 0.05
    dirty_vals = rng.choice([0, -5, 115, 220], size=int(dirty_mask.sum()))
    age[dirty_mask] = dirty_vals

    # ~25% missing gender as observed in KKBox members_v3
    gender = rng.choice(["male", "female", ""], size=n, p=[0.39, 0.36, 0.25])
    registered_via = rng.choice([3, 4, 7, 9, 13], size=n, p=[0.12, 0.10, 0.52, 0.22, 0.04])

    # Tenure between 35 and 1,200 days before 2017-02-28
    tenure_days = rng.integers(35, 1200, size=n)
    cutoff_feb = pd.Timestamp("2017-02-28")
    reg_dates = cutoff_feb - pd.to_timedelta(tenure_days, unit="D")

    members = pd.DataFrame(
        {
            "msno": msno,
            "city": city,
            "bd": age,
            "gender": gender,
            "registered_via": registered_via,
            "registration_init_time": _to_yyyymmdd(pd.Series(reg_dates)),
        }
    )
    return members, tenure_days


def _generate_latent_profiles(
    rng: np.random.Generator,
    n: int,
    tenure_days: np.ndarray,
) -> dict[str, np.ndarray]:
    """Create latent subscriber traits driving transactions, listening, and churn."""
    plan_idx = rng.choice(len(PLAN_CATALOG), size=n, p=PLAN_PROBS)
    plan_days = np.array([PLAN_CATALOG[i][0] for i in plan_idx], dtype=np.int64)
    plan_price = np.array([PLAN_CATALOG[i][1] for i in plan_idx], dtype=np.int64)

    # Longer-tenure subscribers more likely to be on auto-renew
    auto_renew_prob = np.clip(0.58 + 0.00025 * tenure_days, 0.55, 0.90)
    is_auto_renew = (rng.random(n) < auto_renew_prob).astype(np.int64)

    # Engagement tier & recent decay trait (drives realistic listening drops)
    base_engagement = rng.gamma(shape=2.2, scale=0.45, size=n)
    decay_feb = rng.normal(0.0, 0.35, size=n)
    decay_mar = 0.5 * decay_feb + rng.normal(0.0, 0.35, size=n)

    # Prior cancellation / payment friction flags
    cancel_feb = (rng.random(n) < np.where(is_auto_renew == 0, 0.14, 0.03)).astype(np.int64)
    payment_friction = (rng.random(n) < 0.06).astype(np.int64)
    payment_method = rng.choice([36, 38, 39, 40, 41], size=n, p=[0.10, 0.14, 0.14, 0.12, 0.50])

    return {
        "plan_days": plan_days,
        "plan_price": plan_price,
        "is_auto_renew": is_auto_renew,
        "base_engagement": base_engagement,
        "decay_feb": decay_feb,
        "decay_mar": decay_mar,
        "cancel_feb": cancel_feb,
        "payment_friction": payment_friction,
        "payment_method": payment_method,
    }


def _generate_transactions(
    rng: np.random.Generator,
    msno: np.ndarray,
    profiles: dict[str, np.ndarray],
    tenure_days: np.ndarray,
    churn_feb: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate historical transactions.csv (<= 2017-02-28) and March transactions_v2.csv."""
    n = len(msno)
    # 4 historical monthly cycles before March 2017: Nov 2016, Dec 2016, Jan 2017, Feb 2017
    hist_months = [
        date(2016, 11, 1),
        date(2016, 12, 1),
        date(2017, 1, 1),
        date(2017, 2, 1),
    ]
    hist_frames: list[pd.DataFrame] = []

    for m_idx, month_start in enumerate(hist_months):
        min_tenure_needed = (3 - m_idx) * 30
        active_mask = tenure_days >= min_tenure_needed
        idx = np.where(active_mask)[0]
        k = len(idx)

        day_offsets = rng.integers(0, 27, size=k)
        txn_dates = pd.Timestamp(month_start) + pd.to_timedelta(day_offsets, unit="D")

        p_days = profiles["plan_days"][idx].copy()
        p_price = profiles["plan_price"][idx].copy()
        paid = p_price.copy()

        # Occasional promotional discount (~8%) or failed/zero payment (~2%)
        promo_mask = rng.random(k) < 0.08
        paid[promo_mask] = np.round(paid[promo_mask] * 0.85).astype(np.int64)
        zero_pay = rng.random(k) < (0.015 + 0.05 * profiles["payment_friction"][idx])
        paid[zero_pay] = 0

        expire_dates = txn_dates + pd.to_timedelta(p_days, unit="D")

        # Inject ~0.2% known KKBox dirty plan_days=0 and expire<txn anomalies
        dirty_plan = rng.random(k) < 0.002
        p_days[dirty_plan] = 0

        is_cancel = np.zeros(k, dtype=np.int64)
        if m_idx == 3:
            is_cancel = profiles["cancel_feb"][idx]

        hist_frames.append(
            pd.DataFrame(
                {
                    "msno": msno[idx],
                    "payment_method_id": profiles["payment_method"][idx],
                    "payment_plan_days": p_days,
                    "plan_list_price": p_price,
                    "actual_amount_paid": paid,
                    "is_auto_renew": profiles["is_auto_renew"][idx],
                    "transaction_date": _to_yyyymmdd(pd.Series(txn_dates)),
                    "membership_expire_date": _to_yyyymmdd(pd.Series(expire_dates)),
                    "is_cancel": is_cancel,
                }
            )
        )

    transactions_v1 = pd.concat(hist_frames, ignore_index=True)

    # March 2017 transactions (transactions_v2.csv): mainly non-churners from Feb cohort
    mar_renew_prob = np.where(churn_feb == 0, 0.94, 0.08)
    mar_idx = np.where(rng.random(n) < mar_renew_prob)[0]
    k_mar = len(mar_idx)
    mar_offsets = rng.integers(0, 30, size=k_mar)
    mar_txn_dates = pd.Timestamp("2017-03-01") + pd.to_timedelta(mar_offsets, unit="D")
    mar_p_days = profiles["plan_days"][mar_idx]
    mar_p_price = profiles["plan_price"][mar_idx]
    mar_paid = mar_p_price.copy()
    mar_expire = mar_txn_dates + pd.to_timedelta(mar_p_days, unit="D")
    mar_cancel = (
        rng.random(k_mar) < np.where(profiles["is_auto_renew"][mar_idx] == 0, 0.12, 0.03)
    ).astype(np.int64)

    transactions_v2 = pd.DataFrame(
        {
            "msno": msno[mar_idx],
            "payment_method_id": profiles["payment_method"][mar_idx],
            "payment_plan_days": mar_p_days,
            "plan_list_price": mar_p_price,
            "actual_amount_paid": mar_paid,
            "is_auto_renew": profiles["is_auto_renew"][mar_idx],
            "transaction_date": _to_yyyymmdd(pd.Series(mar_txn_dates)),
            "membership_expire_date": _to_yyyymmdd(pd.Series(mar_expire)),
            "is_cancel": mar_cancel,
        }
    )
    return transactions_v1, transactions_v2


def _generate_logs_window(
    rng: np.random.Generator,
    msno: np.ndarray,
    base_engagement: np.ndarray,
    decay_signal: np.ndarray,
    start_date: date,
    n_days: int,
) -> pd.DataFrame:
    """Generate vectorized daily user listening logs for a given date window."""
    n = len(msno)
    frames: list[pd.DataFrame] = []

    for day_offset in range(n_days):
        cur_date = start_date + timedelta(days=day_offset)
        date_int = int(cur_date.strftime("%Y%m%d"))
        progress = day_offset / max(n_days - 1, 1)

        # Users with negative decay_signal reduce activity toward the end of the window
        effective_eng = np.clip(base_engagement * np.exp(decay_signal * progress), 0.05, 5.0)
        active_prob = np.clip(0.18 + 0.24 * effective_eng, 0.03, 0.88)
        active_idx = np.where(rng.random(n) < active_prob)[0]
        k = len(active_idx)
        if k == 0:
            continue

        eng_k = effective_eng[active_idx]
        num_100 = rng.poisson(lam=np.clip(8.0 * eng_k, 1.0, 45.0))
        num_25 = rng.poisson(lam=np.clip(2.8 / np.sqrt(eng_k), 0.5, 12.0))
        num_50 = rng.poisson(lam=1.2, size=k)
        num_75 = rng.poisson(lam=0.9, size=k)
        num_985 = rng.poisson(lam=1.1, size=k)
        total_plays = num_25 + num_50 + num_75 + num_985 + num_100
        num_unq = np.maximum(1, np.round(total_plays * rng.uniform(0.55, 0.95, size=k))).astype(int)

        total_secs = (
            num_100 * rng.uniform(190.0, 250.0, size=k)
            + num_985 * 200.0
            + num_75 * 150.0
            + num_50 * 100.0
            + num_25 * 35.0
        ).round(3)

        # Inject ~0.3% negative total_secs anomalies (known KKBox data issue)
        bad_secs = rng.random(k) < 0.003
        total_secs[bad_secs] = -rng.uniform(10.0, 500.0, size=int(bad_secs.sum())).round(3)

        frames.append(
            pd.DataFrame(
                {
                    "msno": msno[active_idx],
                    "date": np.full(k, date_int, dtype=np.int64),
                    "num_25": num_25,
                    "num_50": num_50,
                    "num_75": num_75,
                    "num_985": num_985,
                    "num_100": num_100,
                    "num_unq": num_unq,
                    "total_secs": total_secs,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def generate_synthetic_kkbox_dataset(
    output_dir: Path,
    cfg: SyntheticConfig | None = None,
) -> dict[str, Any]:
    """Generate all 7 KKBox-schema CSV files plus a provenance metadata JSON."""
    params = cfg or SyntheticConfig()
    rng = np.random.default_rng(params.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating synthetic KKBox-schema dataset | subscribers=%s | seed=%s",
        f"{params.n_subscribers:,}",
        params.seed,
    )

    members, tenure_days = _generate_members(rng, params.n_subscribers)
    msno = members["msno"].to_numpy()
    profiles = _generate_latent_profiles(rng, params.n_subscribers, tenure_days)

    # Structural churn risk for Feb 2017 cohort (train.csv -> March churn)
    logits_feb = (
        -1.35 * profiles["is_auto_renew"]
        + 1.65 * profiles["cancel_feb"]
        + 0.85 * profiles["payment_friction"]
        - 0.70 * profiles["base_engagement"]
        - 1.20 * profiles["decay_feb"]
        - 0.0012 * tenure_days
        + 0.0015 * (profiles["plan_price"] / (profiles["plan_days"] / 30.0) - 149.0)
        + rng.normal(0.0, 0.55, size=params.n_subscribers)
    )
    prob_feb = _calibrate_intercept(logits_feb, params.base_churn_rate)
    churn_feb = (rng.random(params.n_subscribers) < prob_feb).astype(np.int64)
    train_v1 = pd.DataFrame({"msno": msno, "is_churn": churn_feb})

    transactions_v1, transactions_v2 = _generate_transactions(
        rng=rng,
        msno=msno,
        profiles=profiles,
        tenure_days=tenure_days,
        churn_feb=churn_feb,
    )

    # Out-of-time Mar 2017 cohort (train_v2.csv -> April churn) for active March subscribers
    mar_active_msno = transactions_v2["msno"].unique()
    mar_mask = np.isin(msno, mar_active_msno)
    mar_indices = np.where(mar_mask)[0]
    mar_cancel_map = (
        transactions_v2.groupby("msno")["is_cancel"].max().reindex(msno[mar_indices]).to_numpy()
    )

    logits_mar = (
        -1.30 * profiles["is_auto_renew"][mar_indices]
        + 1.55 * mar_cancel_map
        + 0.80 * profiles["payment_friction"][mar_indices]
        - 0.65 * profiles["base_engagement"][mar_indices]
        - 1.25 * profiles["decay_mar"][mar_indices]
        - 0.0011 * tenure_days[mar_indices]
        + rng.normal(0.0, 0.55, size=len(mar_indices))
    )
    prob_mar = _calibrate_intercept(logits_mar, params.base_churn_rate)
    churn_mar = (rng.random(len(mar_indices)) < prob_mar).astype(np.int64)
    train_v2 = pd.DataFrame({"msno": msno[mar_indices], "is_churn": churn_mar})

    # Daily listening logs: Jan-Feb 2017 (user_logs.csv) and Mar 2017 (user_logs_v2.csv)
    pre_start = date(2017, 2, 28) - timedelta(days=params.log_window_days_pre - 1)
    user_logs_v1 = _generate_logs_window(
        rng=rng,
        msno=msno,
        base_engagement=profiles["base_engagement"],
        decay_signal=profiles["decay_feb"],
        start_date=pre_start,
        n_days=params.log_window_days_pre,
    )
    user_logs_v2 = _generate_logs_window(
        rng=rng,
        msno=msno[mar_indices],
        base_engagement=profiles["base_engagement"][mar_indices],
        decay_signal=profiles["decay_mar"][mar_indices],
        start_date=date(2017, 3, 1),
        n_days=31,
    )

    outputs: dict[str, pd.DataFrame] = {
        "train.csv": train_v1,
        "train_v2.csv": train_v2,
        "members_v3.csv": members,
        "transactions.csv": transactions_v1,
        "transactions_v2.csv": transactions_v2,
        "user_logs.csv": user_logs_v1,
        "user_logs_v2.csv": user_logs_v2,
    }

    row_counts: dict[str, int] = {}
    for filename, df in outputs.items():
        path = output_dir / filename
        df.to_csv(path, index=False)
        row_counts[filename] = len(df)
        logger.info("Wrote %s (%s rows)", path.name, f"{len(df):,}")

    metadata: dict[str, Any] = {
        "data_source": "synthetic_kkbox_schema",
        "is_synthetic": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": params.seed,
        "n_subscribers": params.n_subscribers,
        "train_churn_rate": round(float(train_v1["is_churn"].mean()), 4),
        "train_v2_churn_rate": round(float(train_v2["is_churn"].mean()), 4),
        "row_counts": row_counts,
    }
    (output_dir / "synthetic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
