"""Customer Analytics & Data Intelligence Engine (Module A).

Computes standardized subscription KPIs, monthly billing trends, tenure cohort
retention, engagement decay diagnostics, payment/plan diagnostics, and
business-interpretable lifecycle segments strictly respecting each cohort's
`as_of_date` cutoff (zero future leakage).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session

logger = logging.getLogger("churnmonk.analytics.kpis")

# Core subscriber-cohort snapshot CTE reused across analytics marts.
# Every join enforces event_date <= as_of_date so future events never leak.
_SUBSCRIBER_SNAPSHOT_CTE = """
WITH latest_txn AS (
    SELECT
        l.msno,
        l.as_of_date,
        l.split,
        l.cohort_label,
        l.is_churn,
        t.payment_method_id,
        t.effective_plan_days,
        t.plan_list_price,
        t.actual_amount_paid,
        t.mrr_equivalent,
        t.is_auto_renew,
        t.is_cancel AS latest_is_cancel,
        t.is_zero_payment AS latest_is_zero_payment,
        t.is_discounted_txn AS latest_is_discounted,
        t.transaction_date AS latest_txn_date,
        t.membership_expire_date AS latest_expire_date,
        ROW_NUMBER() OVER (
            PARTITION BY l.msno, l.as_of_date
            ORDER BY t.transaction_date DESC, t.membership_expire_date DESC
        ) AS rn
    FROM labels l
    LEFT JOIN transactions t
        ON l.msno = t.msno
       AND t.transaction_date <= l.as_of_date
),
txn_30d AS (
    SELECT
        l.msno,
        l.as_of_date,
        COUNT(t.transaction_date) AS txn_count_90d,
        MAX(CASE WHEN (l.as_of_date - t.transaction_date) <= 30 THEN t.is_cancel ELSE 0 END)
            AS had_cancel_30d,
        SUM(CASE WHEN (l.as_of_date - t.transaction_date) <= 90 THEN t.is_zero_payment ELSE 0 END)
            AS zero_pay_count_90d,
        SUM(COALESCE(t.actual_amount_paid, 0.0)) AS historical_revenue_to_date
    FROM labels l
    LEFT JOIN transactions t
        ON l.msno = t.msno
       AND t.transaction_date <= l.as_of_date
    GROUP BY l.msno, l.as_of_date
),
logs_30d AS (
    SELECT
        l.msno,
        l.as_of_date,
        COUNT(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 0 AND 29 THEN 1 END)
            AS active_days_30d,
        COALESCE(
            SUM(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 0 AND 29 THEN u.total_secs_clean END),
            0.0
        ) / 3600.0 AS listening_hours_30d,
        COALESCE(
            SUM(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 0 AND 13 THEN u.total_secs_clean END),
            0.0
        ) / 3600.0 AS listening_hours_last_14d,
        COALESCE(
            SUM(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 14 AND 27 THEN u.total_secs_clean END),
            0.0
        ) / 3600.0 AS listening_hours_prev_14d,
        AVG(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 0 AND 29 THEN u.completion_rate END)
            AS avg_completion_rate_30d,
        COALESCE(
            SUM(CASE WHEN (l.as_of_date - u.log_date) BETWEEN 0 AND 29 THEN u.num_unq END),
            0
        ) AS unique_songs_30d
    FROM labels l
    LEFT JOIN user_logs u
        ON l.msno = u.msno
       AND u.log_date <= l.as_of_date
       AND (l.as_of_date - u.log_date) BETWEEN 0 AND 29
    GROUP BY l.msno, l.as_of_date
),
snapshot AS (
    SELECT
        lt.msno,
        lt.as_of_date,
        lt.split,
        lt.cohort_label,
        lt.is_churn,
        m.city,
        m.age_clean,
        m.gender_clean,
        m.registered_via,
        m.registration_date,
        GREATEST(COALESCE(lt.as_of_date - m.registration_date, 0), 0) AS tenure_days,
        lt.payment_method_id,
        lt.effective_plan_days,
        CASE
            WHEN lt.effective_plan_days IS NULL THEN 'Unknown'
            WHEN lt.effective_plan_days <= 35 THEN 'Monthly (30d)'
            WHEN lt.effective_plan_days <= 100 THEN 'Quarterly (90d)'
            WHEN lt.effective_plan_days <= 200 THEN 'Semi-Annual (180d)'
            ELSE 'Annual (365d)'
        END AS plan_tier,
        COALESCE(lt.mrr_equivalent, 0.0) AS mrr_equivalent,
        COALESCE(lt.is_auto_renew, 0) AS is_auto_renew,
        COALESCE(t30.had_cancel_30d, 0) AS had_cancel_30d,
        COALESCE(t30.zero_pay_count_90d, 0) AS zero_pay_count_90d,
        COALESCE(t30.historical_revenue_to_date, 0.0) AS historical_revenue_to_date,
        COALESCE(lg.active_days_30d, 0) AS active_days_30d,
        ROUND(COALESCE(lg.listening_hours_30d, 0.0), 3) AS listening_hours_30d,
        ROUND(COALESCE(lg.listening_hours_last_14d, 0.0), 3) AS listening_hours_last_14d,
        ROUND(COALESCE(lg.listening_hours_prev_14d, 0.0), 3) AS listening_hours_prev_14d,
        ROUND(
            (COALESCE(lg.listening_hours_last_14d, 0.0) + 0.1)
            / (COALESCE(lg.listening_hours_prev_14d, 0.0) + 0.1),
            4
        ) AS engagement_velocity_14d,
        ROUND(COALESCE(lg.avg_completion_rate_30d, 0.0), 4) AS avg_completion_rate_30d,
        COALESCE(lg.unique_songs_30d, 0) AS unique_songs_30d
    FROM latest_txn lt
    LEFT JOIN members m ON lt.msno = m.msno
    LEFT JOIN txn_30d t30 ON lt.msno = t30.msno AND lt.as_of_date = t30.as_of_date
    LEFT JOIN logs_30d lg ON lt.msno = lg.msno AND lt.as_of_date = lg.as_of_date
    WHERE lt.rn = 1
)
"""


def _query_executive_kpis(conn: duckdb.DuckDBPyConnection, gross_margin: float) -> pd.DataFrame:
    sql = f"""
    {_SUBSCRIBER_SNAPSHOT_CTE}
    SELECT
        split,
        cohort_label,
        as_of_date,
        COUNT(*) AS eligible_subscribers,
        SUM(is_churn) AS churned_subscribers,
        COUNT(*) - SUM(is_churn) AS retained_subscribers,
        ROUND(AVG(is_churn), 4) AS monthly_churn_rate,
        ROUND(1.0 - AVG(is_churn), 4) AS renewal_rate,
        SUM(CASE WHEN mrr_equivalent > 0 THEN 1 ELSE 0 END) AS active_paid_subscribers,
        ROUND(SUM(mrr_equivalent), 2) AS total_mrr,
        ROUND(
            SUM(mrr_equivalent)
            / NULLIF(SUM(CASE WHEN mrr_equivalent > 0 THEN 1 ELSE 0 END), 0),
            2
        ) AS arpu,
        ROUND(SUM(mrr_equivalent) * {gross_margin}, 2) AS monthly_contribution_margin,
        ROUND(SUM(CASE WHEN is_churn = 1 THEN mrr_equivalent ELSE 0.0 END), 2)
            AS churned_monthly_mrr,
        ROUND(AVG(tenure_days), 1) AS avg_tenure_days,
        ROUND(AVG(is_auto_renew), 4) AS auto_renew_rate,
        ROUND(AVG(had_cancel_30d), 4) AS recent_cancel_rate,
        ROUND(AVG(CASE WHEN zero_pay_count_90d > 0 THEN 1.0 ELSE 0.0 END), 4)
            AS payment_friction_rate,
        ROUND(AVG(active_days_30d), 2) AS avg_active_days_30d,
        ROUND(AVG(listening_hours_30d), 2) AS avg_listening_hours_30d
    FROM snapshot
    GROUP BY split, cohort_label, as_of_date
    ORDER BY as_of_date
    """
    return conn.execute(sql).df()


def _query_monthly_trends(conn: duckdb.DuckDBPyConnection, gross_margin: float) -> pd.DataFrame:
    sql = f"""
    SELECT
        DATE_TRUNC('month', transaction_date)::DATE AS billing_month,
        COUNT(DISTINCT msno) AS active_subscribers,
        COUNT(*) AS total_transactions,
        ROUND(SUM(COALESCE(mrr_equivalent, 0.0)), 2) AS total_mrr,
        ROUND(
            SUM(COALESCE(mrr_equivalent, 0.0)) / NULLIF(COUNT(DISTINCT msno), 0),
            2
        ) AS arpu,
        ROUND(SUM(COALESCE(mrr_equivalent, 0.0)) * {gross_margin}, 2)
            AS monthly_contribution_margin,
        ROUND(AVG(is_auto_renew), 4) AS auto_renew_rate,
        ROUND(AVG(is_discounted_txn), 4) AS discount_txn_rate,
        ROUND(AVG(is_zero_payment), 4) AS zero_payment_rate,
        ROUND(AVG(is_cancel), 4) AS cancel_txn_rate
    FROM transactions
    WHERE transaction_date IS NOT NULL
    GROUP BY DATE_TRUNC('month', transaction_date)::DATE
    ORDER BY billing_month
    """
    return conn.execute(sql).df()


def _query_cohort_retention(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = f"""
    {_SUBSCRIBER_SNAPSHOT_CTE},
    banded AS (
        SELECT
            *,
            CASE
                WHEN tenure_days < 90 THEN '1_Under_90d'
                WHEN tenure_days < 180 THEN '2_90_to_180d'
                WHEN tenure_days < 365 THEN '3_180_to_365d'
                WHEN tenure_days < 730 THEN '4_1_to_2_Years'
                ELSE '5_Over_2_Years'
            END AS tenure_band
        FROM snapshot
    )
    SELECT
        split,
        as_of_date,
        tenure_band,
        COUNT(*) AS subscribers,
        SUM(is_churn) AS churned,
        ROUND(AVG(is_churn), 4) AS churn_rate,
        ROUND(1.0 - AVG(is_churn), 4) AS renewal_rate,
        ROUND(AVG(mrr_equivalent), 2) AS avg_mrr,
        ROUND(AVG(is_auto_renew), 4) AS auto_renew_rate,
        ROUND(AVG(listening_hours_30d), 2) AS avg_listening_hours_30d
    FROM banded
    GROUP BY split, as_of_date, tenure_band
    ORDER BY as_of_date, tenure_band
    """
    return conn.execute(sql).df()


def _query_engagement_diagnostics(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = f"""
    {_SUBSCRIBER_SNAPSHOT_CTE}
    SELECT
        split,
        as_of_date,
        CASE WHEN is_churn = 1 THEN 'Churned' ELSE 'Retained' END AS outcome,
        COUNT(*) AS subscribers,
        ROUND(AVG(active_days_30d), 2) AS avg_active_days_30d,
        ROUND(AVG(listening_hours_30d), 2) AS avg_listening_hours_30d,
        ROUND(AVG(listening_hours_last_14d), 2) AS avg_hours_last_14d,
        ROUND(AVG(listening_hours_prev_14d), 2) AS avg_hours_prev_14d,
        ROUND(AVG(engagement_velocity_14d), 3) AS avg_velocity_14d,
        ROUND(AVG(avg_completion_rate_30d), 4) AS avg_completion_rate,
        ROUND(AVG(unique_songs_30d), 1) AS avg_unique_songs_30d
    FROM snapshot
    GROUP BY split, as_of_date, is_churn
    ORDER BY as_of_date, is_churn
    """
    return conn.execute(sql).df()


def _query_payment_diagnostics(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = f"""
    {_SUBSCRIBER_SNAPSHOT_CTE}
    SELECT
        split,
        as_of_date,
        plan_tier,
        is_auto_renew,
        COUNT(*) AS subscribers,
        ROUND(AVG(is_churn), 4) AS churn_rate,
        ROUND(SUM(mrr_equivalent), 2) AS total_mrr,
        ROUND(AVG(mrr_equivalent), 2) AS avg_mrr,
        ROUND(AVG(had_cancel_30d), 4) AS recent_cancel_rate,
        ROUND(AVG(CASE WHEN zero_pay_count_90d > 0 THEN 1.0 ELSE 0.0 END), 4)
            AS payment_friction_rate
    FROM snapshot
    GROUP BY split, as_of_date, plan_tier, is_auto_renew
    ORDER BY as_of_date, plan_tier, is_auto_renew DESC
    """
    return conn.execute(sql).df()


def _query_subscriber_segments(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = f"""
    {_SUBSCRIBER_SNAPSHOT_CTE},
    segmented AS (
        SELECT
            *,
            CASE
                WHEN zero_pay_count_90d > 0 THEN 'Payment Friction'
                WHEN had_cancel_30d = 1 THEN 'Recent Canceler'
                WHEN engagement_velocity_14d < 0.70 THEN 'Declining Engagement'
                WHEN is_auto_renew = 0 AND mrr_equivalent >= 149.0 THEN 'High-Value Manual Renew'
                WHEN is_auto_renew = 1 AND active_days_30d >= 10 THEN 'Core Healthy Auto-Renew'
                ELSE 'Casual / Low-Usage'
            END AS lifecycle_segment
        FROM snapshot
    )
    SELECT
        split,
        as_of_date,
        lifecycle_segment,
        COUNT(*) AS subscribers,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY split), 2)
            AS subscriber_share_pct,
        ROUND(AVG(is_churn), 4) AS churn_rate,
        ROUND(SUM(mrr_equivalent), 2) AS total_mrr,
        ROUND(SUM(mrr_equivalent) * 100.0 / NULLIF(SUM(SUM(mrr_equivalent)) OVER (PARTITION BY split), 0), 2)
            AS mrr_share_pct,
        ROUND(AVG(listening_hours_30d), 2) AS avg_listening_hours_30d
    FROM segmented
    GROUP BY split, as_of_date, lifecycle_segment
    ORDER BY as_of_date, churn_rate DESC
    """
    return conn.execute(sql).df()


def build_analytics_marts(
    duckdb_path: Path | None = None,
    marts_dir: Path | None = None,
    summary_output_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Build all Module A analytical marts, save Parquet + DuckDB views, and return summary."""
    cfg = config or get_config()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    out_dir = (marts_dir or (cfg.paths.processed_data_dir / "marts")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not db_file.exists():
        raise FileNotFoundError(
            f"DuckDB catalog not found at {db_file}. Run scripts/ingest_data.py first."
        )

    gross_margin = cfg.economics.gross_margin
    logger.info("Building Module A analytical marts | db=%s | margin=%.2f", db_file, gross_margin)

    with duckdb_session(db_path=db_file, config=cfg) as conn:
        marts: dict[str, pd.DataFrame] = {
            "mart_executive_kpis": _query_executive_kpis(conn, gross_margin),
            "mart_monthly_trends": _query_monthly_trends(conn, gross_margin),
            "mart_cohort_retention": _query_cohort_retention(conn),
            "mart_engagement_diagnostics": _query_engagement_diagnostics(conn),
            "mart_payment_diagnostics": _query_payment_diagnostics(conn),
            "mart_subscriber_segments": _query_subscriber_segments(conn),
        }

        mart_paths: dict[str, str] = {}
        mart_rows: dict[str, int] = {}

        for mart_name, df in marts.items():
            pq_path = out_dir / f"{mart_name}.parquet"
            df.to_parquet(pq_path, index=False)
            conn.execute(
                f"CREATE OR REPLACE VIEW {mart_name} AS "
                f"SELECT * FROM read_parquet('{pq_path.as_posix()}')"
            )
            mart_paths[mart_name] = str(pq_path)
            mart_rows[mart_name] = len(df)
            logger.info("Materialized %s (%s rows)", mart_name, len(df))

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "assumptions": {
            "currency": cfg.economics.currency,
            "gross_margin": gross_margin,
            "churn_denominator": "Expiring subscriber cohort at as_of_date",
            "temporal_guardrail": "All transaction & listening joins restricted to event_date <= as_of_date",
        },
        "mart_rows": mart_rows,
        "mart_paths": mart_paths,
        "executive_kpis": json.loads(
            marts["mart_executive_kpis"].to_json(orient="records", date_format="iso")
        ),
        "monthly_trends": json.loads(
            marts["mart_monthly_trends"].to_json(orient="records", date_format="iso")
        ),
        "subscriber_segments": json.loads(
            marts["mart_subscriber_segments"].to_json(orient="records", date_format="iso")
        ),
    }

    if summary_output_path is not None:
        summary_output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved analytics summary JSON to %s", summary_output_path)

    return summary
