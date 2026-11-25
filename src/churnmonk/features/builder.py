"""Leakage-free temporal feature engineering pipeline for ChurnMonk (Module B).

Computes point-in-time subscriber features strictly using events on or before
each cohort's `as_of_date` cutoff, materializes `data/processed/features.parquet`,
registers a DuckDB `features` view, and enforces hard temporal leakage assertions.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session

logger = logging.getLogger("churnmonk.features.builder")

ID_AND_TARGET_COLUMNS: tuple[str, ...] = (
    "msno",
    "as_of_date",
    "split",
    "cohort_label",
    "is_churn",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender_clean",
    "city",
    "registered_via",
    "latest_payment_method_id",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    # Lifecycle & member profile
    "tenure_days",
    "age_clean",
    "age_is_valid",
    # Latest contract & billing state
    "latest_plan_days",
    "latest_list_price",
    "latest_amount_paid",
    "latest_mrr",
    "latest_is_auto_renew",
    "latest_is_cancel",
    "latest_is_discounted",
    "days_since_last_txn",
    "days_to_expiry",
    # Historical billing behavior
    "txn_count_total",
    "txn_count_90d",
    "cancel_count_30d",
    "cancel_count_90d",
    "zero_pay_count_90d",
    "discount_rate_90d",
    "auto_renew_rate_90d",
    "historical_revenue_total",
    "avg_mrr_90d",
    "mrr_delta_latest_vs_avg",
    # Multi-window listening volume & quality
    "active_days_7d",
    "active_days_14d",
    "active_days_30d",
    "active_days_60d",
    "listening_hours_7d",
    "listening_hours_14d",
    "listening_hours_30d",
    "total_plays_30d",
    "unique_songs_30d",
    "avg_completion_rate_30d",
    "skip_rate_30d",
    "unique_song_ratio_30d",
    "avg_daily_hours_active_30d",
    # Engagement decay & recency
    "has_listening_30d",
    "days_since_last_listen",
    "engagement_velocity_14d",
    "active_days_velocity_14d",
    "active_days_ratio_7d_30d",
)

ALL_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Fast equi-hash aggregation query enforcing event_date <= as_of_date in every CTE.
_FEATURE_SQL = """
WITH txn_filtered AS (
    SELECT
        l.msno,
        l.as_of_date,
        t.payment_method_id,
        t.effective_plan_days,
        t.plan_list_price,
        t.actual_amount_paid,
        t.mrr_equivalent,
        t.is_auto_renew,
        t.is_cancel,
        t.is_zero_payment,
        t.is_discounted_txn,
        t.transaction_date,
        t.membership_expire_date,
        (l.as_of_date - t.transaction_date) AS days_before_cutoff
    FROM labels l
    INNER JOIN transactions t
        ON l.msno = t.msno
    WHERE t.transaction_date <= l.as_of_date
),
latest_txn AS (
    SELECT
        msno,
        as_of_date,
        payment_method_id AS latest_payment_method_id,
        effective_plan_days AS latest_plan_days,
        plan_list_price AS latest_list_price,
        actual_amount_paid AS latest_amount_paid,
        mrr_equivalent AS latest_mrr,
        is_auto_renew AS latest_is_auto_renew,
        is_cancel AS latest_is_cancel,
        is_discounted_txn AS latest_is_discounted,
        transaction_date AS latest_txn_date,
        membership_expire_date AS latest_expire_date,
        days_before_cutoff AS days_since_last_txn
    FROM (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY msno, as_of_date
                ORDER BY transaction_date DESC, membership_expire_date DESC,
                         actual_amount_paid DESC, is_cancel DESC
            ) AS rn
        FROM txn_filtered
    )
    WHERE rn = 1
),
txn_agg AS (
    SELECT
        msno,
        as_of_date,
        MAX(transaction_date) AS _audit_max_txn_date,
        COUNT(*) AS txn_count_total,
        COUNT(*) FILTER (WHERE days_before_cutoff <= 90) AS txn_count_90d,
        COALESCE(SUM(is_cancel) FILTER (WHERE days_before_cutoff <= 30), 0) AS cancel_count_30d,
        COALESCE(SUM(is_cancel) FILTER (WHERE days_before_cutoff <= 90), 0) AS cancel_count_90d,
        COALESCE(SUM(is_zero_payment) FILTER (WHERE days_before_cutoff <= 90), 0)
            AS zero_pay_count_90d,
        COALESCE(AVG(is_discounted_txn) FILTER (WHERE days_before_cutoff <= 90), 0.0)
            AS discount_rate_90d,
        COALESCE(AVG(is_auto_renew) FILTER (WHERE days_before_cutoff <= 90), 0.0)
            AS auto_renew_rate_90d,
        COALESCE(SUM(actual_amount_paid), 0.0) AS historical_revenue_total,
        AVG(mrr_equivalent) FILTER (WHERE days_before_cutoff <= 90) AS avg_mrr_90d
    FROM txn_filtered
    GROUP BY msno, as_of_date
),
log_agg AS (
    SELECT
        l.msno,
        l.as_of_date,
        MAX(u.log_date) AS _audit_max_log_date,
        COUNT(*) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 6) AS active_days_7d,
        COUNT(*) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 13) AS active_days_14d,
        COUNT(*) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 14 AND 27)
            AS active_days_prev_14d,
        COUNT(*) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29) AS active_days_30d,
        COUNT(*) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 59) AS active_days_60d,
        COALESCE(
            SUM(u.total_secs_clean) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 6),
            0.0
        ) / 3600.0 AS listening_hours_7d,
        COALESCE(
            SUM(u.total_secs_clean) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 13),
            0.0
        ) / 3600.0 AS listening_hours_14d,
        COALESCE(
            SUM(u.total_secs_clean) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 14 AND 27),
            0.0
        ) / 3600.0 AS listening_hours_prev_14d,
        COALESCE(
            SUM(u.total_secs_clean) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29),
            0.0
        ) / 3600.0 AS listening_hours_30d,
        COALESCE(
            SUM(u.total_plays) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29),
            0
        ) AS total_plays_30d,
        COALESCE(
            SUM(u.num_25) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29),
            0
        ) AS num_25_30d,
        COALESCE(
            SUM(u.num_unq) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29),
            0
        ) AS unique_songs_30d,
        AVG(u.completion_rate) FILTER (WHERE (l.as_of_date - u.log_date) BETWEEN 0 AND 29)
            AS avg_completion_rate_30d
    FROM labels l
    INNER JOIN user_logs u
        ON l.msno = u.msno
    WHERE u.log_date <= l.as_of_date
      AND (l.as_of_date - u.log_date) <= 60
    GROUP BY l.msno, l.as_of_date
)
SELECT
    l.msno,
    l.as_of_date,
    l.split,
    l.cohort_label,
    l.is_churn,
    -- Categorical features
    COALESCE(m.gender_clean, 'unknown') AS gender_clean,
    COALESCE(m.city, -1) AS city,
    COALESCE(m.registered_via, -1) AS registered_via,
    COALESCE(lt.latest_payment_method_id, -1) AS latest_payment_method_id,
    -- Lifecycle & member profile
    GREATEST(COALESCE(l.as_of_date - m.registration_date, 0), 0) AS tenure_days,
    m.age_clean,
    CASE WHEN COALESCE(m.age_is_valid, FALSE) THEN 1 ELSE 0 END AS age_is_valid,
    -- Latest contract & billing state
    lt.latest_plan_days,
    COALESCE(lt.latest_list_price, 0.0) AS latest_list_price,
    COALESCE(lt.latest_amount_paid, 0.0) AS latest_amount_paid,
    COALESCE(lt.latest_mrr, 0.0) AS latest_mrr,
    COALESCE(lt.latest_is_auto_renew, 0) AS latest_is_auto_renew,
    COALESCE(lt.latest_is_cancel, 0) AS latest_is_cancel,
    COALESCE(lt.latest_is_discounted, 0) AS latest_is_discounted,
    COALESCE(lt.days_since_last_txn, 999) AS days_since_last_txn,
    CAST(lt.latest_expire_date - l.as_of_date AS DOUBLE) AS days_to_expiry,
    -- Historical billing behavior
    COALESCE(ta.txn_count_total, 0) AS txn_count_total,
    COALESCE(ta.txn_count_90d, 0) AS txn_count_90d,
    COALESCE(ta.cancel_count_30d, 0) AS cancel_count_30d,
    COALESCE(ta.cancel_count_90d, 0) AS cancel_count_90d,
    COALESCE(ta.zero_pay_count_90d, 0) AS zero_pay_count_90d,
    ROUND(COALESCE(ta.discount_rate_90d, 0.0), 4) AS discount_rate_90d,
    ROUND(COALESCE(ta.auto_renew_rate_90d, 0.0), 4) AS auto_renew_rate_90d,
    ROUND(COALESCE(ta.historical_revenue_total, 0.0), 2) AS historical_revenue_total,
    ROUND(COALESCE(ta.avg_mrr_90d, 0.0), 2) AS avg_mrr_90d,
    ROUND(COALESCE(lt.latest_mrr, 0.0) - COALESCE(ta.avg_mrr_90d, 0.0), 2)
        AS mrr_delta_latest_vs_avg,
    -- Multi-window listening volume & quality
    COALESCE(lg.active_days_7d, 0) AS active_days_7d,
    COALESCE(lg.active_days_14d, 0) AS active_days_14d,
    COALESCE(lg.active_days_30d, 0) AS active_days_30d,
    COALESCE(lg.active_days_60d, 0) AS active_days_60d,
    ROUND(COALESCE(lg.listening_hours_7d, 0.0), 4) AS listening_hours_7d,
    ROUND(COALESCE(lg.listening_hours_14d, 0.0), 4) AS listening_hours_14d,
    ROUND(COALESCE(lg.listening_hours_30d, 0.0), 4) AS listening_hours_30d,
    COALESCE(lg.total_plays_30d, 0) AS total_plays_30d,
    COALESCE(lg.unique_songs_30d, 0) AS unique_songs_30d,
    ROUND(COALESCE(lg.avg_completion_rate_30d, 0.0), 4) AS avg_completion_rate_30d,
    ROUND(
        CASE
            WHEN COALESCE(lg.total_plays_30d, 0) > 0
            THEN CAST(lg.num_25_30d AS DOUBLE) / lg.total_plays_30d
            ELSE 0.0
        END,
        4
    ) AS skip_rate_30d,
    ROUND(
        CASE
            WHEN COALESCE(lg.total_plays_30d, 0) > 0
            THEN CAST(lg.unique_songs_30d AS DOUBLE) / lg.total_plays_30d
            ELSE 0.0
        END,
        4
    ) AS unique_song_ratio_30d,
    ROUND(
        CASE
            WHEN COALESCE(lg.active_days_30d, 0) > 0
            THEN COALESCE(lg.listening_hours_30d, 0.0) / lg.active_days_30d
            ELSE 0.0
        END,
        4
    ) AS avg_daily_hours_active_30d,
    -- Engagement decay & recency
    CASE WHEN COALESCE(lg.active_days_30d, 0) > 0 THEN 1 ELSE 0 END AS has_listening_30d,
    COALESCE(l.as_of_date - lg._audit_max_log_date, 999) AS days_since_last_listen,
    ROUND(
        (COALESCE(lg.listening_hours_14d, 0.0) + 0.1)
        / (COALESCE(lg.listening_hours_prev_14d, 0.0) + 0.1),
        4
    ) AS engagement_velocity_14d,
    ROUND(
        (COALESCE(lg.active_days_14d, 0) + 0.5)
        / (COALESCE(lg.active_days_prev_14d, 0) + 0.5),
        4
    ) AS active_days_velocity_14d,
    ROUND(
        CASE
            WHEN COALESCE(lg.active_days_30d, 0) > 0
            THEN CAST(COALESCE(lg.active_days_7d, 0) AS DOUBLE) / lg.active_days_30d
            ELSE 0.0
        END,
        4
    ) AS active_days_ratio_7d_30d,
    -- Temporal audit metadata (excluded from ML model inputs)
    ta._audit_max_txn_date,
    lg._audit_max_log_date
FROM labels l
LEFT JOIN members m ON l.msno = m.msno
LEFT JOIN latest_txn lt ON l.msno = lt.msno AND l.as_of_date = lt.as_of_date
LEFT JOIN txn_agg ta ON l.msno = ta.msno AND l.as_of_date = ta.as_of_date
LEFT JOIN log_agg lg ON l.msno = lg.msno AND l.as_of_date = lg.as_of_date
"""


def _audit_feature_table(conn: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Assert 1:1 row parity with labels and zero post-cutoff event leakage."""
    label_rows = int(conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0])
    feature_rows = int(conn.execute("SELECT COUNT(*) FROM features").fetchone()[0])
    txn_leaks = int(
        conn.execute(
            "SELECT COUNT(*) FROM features WHERE _audit_max_txn_date > as_of_date"
        ).fetchone()[0]
    )
    log_leaks = int(
        conn.execute(
            "SELECT COUNT(*) FROM features WHERE _audit_max_log_date > as_of_date"
        ).fetchone()[0]
    )
    dup_keys = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT msno, as_of_date FROM features
                GROUP BY msno, as_of_date HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )

    checks = {
        "row_count_mismatch": abs(label_rows - feature_rows),
        "duplicate_feature_keys": dup_keys,
        "post_cutoff_txn_leaks": txn_leaks,
        "post_cutoff_log_leaks": log_leaks,
    }
    failures = {k: v for k, v in checks.items() if v > 0}
    if failures:
        raise ValueError(f"Feature table integrity/leakage audit failed: {failures}")
    return checks


def build_feature_table(
    duckdb_path: Path | None = None,
    output_parquet: Path | None = None,
    manifest_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Materialize point-in-time subscriber feature table into Parquet + DuckDB view."""
    cfg = config or get_config()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    out_pq = (output_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    out_manifest = (
        manifest_path or (cfg.paths.processed_data_dir / "feature_manifest.json")
    ).resolve()

    if not db_file.exists():
        raise FileNotFoundError(
            f"DuckDB catalog not found at {db_file}. Run scripts/ingest_data.py first."
        )

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    logger.info("Building point-in-time feature table from %s ...", db_file)

    with duckdb_session(db_path=db_file, config=cfg) as conn:
        conn.execute(
            f"COPY ({_FEATURE_SQL}) TO '{out_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        conn.execute(
            f"CREATE OR REPLACE VIEW features AS SELECT * FROM read_parquet('{out_pq.as_posix()}')"
        )

        audit_checks = _audit_feature_table(conn)

        split_rows = conn.execute(
            """
            SELECT
                split,
                CAST(as_of_date AS VARCHAR) AS as_of_date,
                COUNT(*) AS rows,
                ROUND(AVG(is_churn), 4) AS churn_rate,
                CAST(MAX(_audit_max_txn_date) AS VARCHAR) AS max_txn_date_used,
                CAST(MAX(_audit_max_log_date) AS VARCHAR) AS max_log_date_used
            FROM features
            GROUP BY split, as_of_date
            ORDER BY as_of_date
            """
        ).fetchall()

    elapsed_sec = round(time.perf_counter() - t0, 2)
    splits_summary = [
        {
            "split": r[0],
            "as_of_date": r[1],
            "rows": int(r[2]),
            "churn_rate": float(r[3]),
            "max_txn_date_used": r[4],
            "max_log_date_used": r[5],
        }
        for r in split_rows
    ]

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "output_parquet": str(out_pq),
        "n_categorical_features": len(CATEGORICAL_FEATURES),
        "n_numeric_features": len(NUMERIC_FEATURES),
        "n_total_features": len(ALL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "splits": splits_summary,
        "audit_checks": audit_checks,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Built %s features in %.2fs | audit=%s",
        len(ALL_FEATURES),
        elapsed_sec,
        audit_checks,
    )
    return manifest
