"""Canonical DuckDB ingestion, cleaning, and Parquet lake builder for ChurnMonk.

Transforms raw KKBox-schema CSVs (either real local KKBox files in data/raw/
or license-safe synthetic files in data/synthetic/) into typed, cleaned Parquet
tables registered in DuckDB:
  - labels.parquet       : Unified temporal cohorts (train + oot_val) with as_of_date
  - members.parquet      : Cleaned subscriber demographics & registration dates
  - transactions.parquet : Deduplicated, cleaned billing history + normalized MRR
  - user_logs.parquet    : Cleaned daily listening logs + play totals & completion rate
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session

logger = logging.getLogger("churnmonk.data.ingestion")

# Official KKBox competition snapshot cutoffs
TRAIN_V1_AS_OF = "2017-02-28"
TRAIN_V2_AS_OF = "2017-03-31"


def _existing_paths(source_dir: Path, names: tuple[str, ...]) -> list[Path]:
    return [source_dir / name for name in names if (source_dir / name).exists()]


def _union_csv_sql(paths: list[Path], columns_expr: str) -> str:
    """Build a deduplicating SQL UNION across one or more CSV files."""
    selects = [
        f"SELECT {columns_expr} FROM read_csv_auto('{p.as_posix()}', sample_size=100000)"
        for p in paths
    ]
    return "\nUNION\n".join(selects)


def _validate_processed_lake(conn: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Run hard data-quality contract assertions on the materialized Parquet tables."""
    checks: dict[str, int] = {}

    # 1. No duplicate (msno, as_of_date) keys in labels
    dup_labels = conn.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT msno, as_of_date, COUNT(*) AS cnt
            FROM labels
            GROUP BY msno, as_of_date
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()
    checks["duplicate_label_keys"] = int(dup_labels[0]) if dup_labels else 0

    # 2. Target strictly binary (0 or 1)
    bad_targets = conn.execute(
        "SELECT COUNT(*) FROM labels WHERE is_churn NOT IN (0, 1) OR is_churn IS NULL"
    ).fetchone()
    checks["invalid_churn_targets"] = int(bad_targets[0]) if bad_targets else 0

    # 3. Cleaned age strictly NULL or within [10, 90]
    bad_ages = conn.execute(
        "SELECT COUNT(*) FROM members WHERE age_clean IS NOT NULL AND (age_clean < 10 OR age_clean > 90)"
    ).fetchone()
    checks["invalid_cleaned_ages"] = int(bad_ages[0]) if bad_ages else 0

    # 4. Cleaned total_secs strictly NULL or within [0, 86400]
    bad_secs = conn.execute(
        """
        SELECT COUNT(*) FROM user_logs
        WHERE total_secs_clean IS NOT NULL
          AND (total_secs_clean < 0 OR total_secs_clean > 86400)
        """
    ).fetchone()
    checks["invalid_cleaned_secs"] = int(bad_secs[0]) if bad_secs else 0

    # 5. Cleaned MRR strictly NULL or non-negative
    bad_mrr = conn.execute(
        "SELECT COUNT(*) FROM transactions WHERE mrr_equivalent IS NOT NULL AND mrr_equivalent < 0"
    ).fetchone()
    checks["negative_mrr_rows"] = int(bad_mrr[0]) if bad_mrr else 0

    failures = {k: v for k, v in checks.items() if v > 0}
    if failures:
        raise ValueError(f"Post-ingestion data quality contract failed: {failures}")

    return checks


def build_canonical_lake(
    source_dir: Path,
    processed_dir: Path | None = None,
    duckdb_path: Path | None = None,
    max_subscribers: int | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Ingest raw/synthetic KKBox CSVs into cleaned Parquet tables and DuckDB views."""
    cfg = config or get_config()
    out_dir = (processed_dir or cfg.paths.processed_data_dir).resolve()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    label_files = _existing_paths(source_dir, ("train.csv", "train_v2.csv"))
    member_files = _existing_paths(source_dir, ("members_v3.csv",))
    txn_files = _existing_paths(source_dir, ("transactions.csv", "transactions_v2.csv"))
    log_files = _existing_paths(source_dir, ("user_logs.csv", "user_logs_v2.csv"))

    if not label_files:
        raise FileNotFoundError(f"No train.csv or train_v2.csv found in {source_dir}")
    if not member_files or not txn_files or not log_files:
        raise FileNotFoundError(
            f"Missing required tables in {source_dir}. Need members_v3, transactions, and user_logs."
        )

    is_synthetic = (source_dir / "synthetic_metadata.json").exists()
    data_source = "synthetic_kkbox_schema" if is_synthetic else "kkbox_raw"
    limit_subs = max_subscribers if max_subscribers is not None else cfg.modeling.dev_sample_subscribers
    seed = cfg.compute.random_seed

    labels_pq = out_dir / "labels.parquet"
    members_pq = out_dir / "members.parquet"
    txns_pq = out_dir / "transactions.parquet"
    logs_pq = out_dir / "user_logs.parquet"

    logger.info("Building canonical Parquet lake from %s (%s)", source_dir, data_source)

    with duckdb_session(db_path=db_file, config=cfg) as conn:
        # 1. Build unified raw labels temp table
        label_selects: list[str] = []
        for lf in label_files:
            if lf.name == "train.csv":
                as_of, split, cohort = TRAIN_V1_AS_OF, "train", "2017-03_churn"
            else:
                as_of, split, cohort = TRAIN_V2_AS_OF, "oot_val", "2017-04_churn"
            label_selects.append(
                f"""
                SELECT
                    CAST(msno AS VARCHAR) AS msno,
                    CAST(is_churn AS INTEGER) AS is_churn,
                    DATE '{as_of}' AS as_of_date,
                    '{split}' AS split,
                    '{cohort}' AS cohort_label
                FROM read_csv_auto('{lf.as_posix()}', sample_size=100000)
                """
            )

        conn.execute(f"CREATE OR REPLACE TEMP TABLE _all_labels AS {' UNION ALL '.join(label_selects)}")

        # 2. Deterministic subscriber sampling if dataset exceeds max_subscribers
        total_unique_msno = int(
            conn.execute("SELECT COUNT(DISTINCT msno) FROM _all_labels").fetchone()[0]
        )
        if total_unique_msno > limit_subs:
            logger.info(
                "Downsampling subscribers deterministically: %s -> %s (seed=%s)",
                f"{total_unique_msno:,}",
                f"{limit_subs:,}",
                seed,
            )
            conn.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _selected_msno AS
                SELECT msno
                FROM (SELECT DISTINCT msno FROM _all_labels)
                ORDER BY md5(msno || '_{seed}')
                LIMIT {limit_subs}
                """
            )
        else:
            conn.execute(
                "CREATE OR REPLACE TEMP TABLE _selected_msno AS SELECT DISTINCT msno FROM _all_labels"
            )

        # 3. Export labels.parquet
        conn.execute(
            f"""
            COPY (
                SELECT l.msno, l.is_churn, l.as_of_date, l.split, l.cohort_label
                FROM _all_labels l
                SEMI JOIN _selected_msno s ON l.msno = s.msno
            ) TO '{labels_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        # 4. Export cleaned members.parquet
        members_posix = member_files[0].as_posix()
        conn.execute(
            f"""
            COPY (
                SELECT
                    CAST(m.msno AS VARCHAR) AS msno,
                    CAST(m.city AS INTEGER) AS city,
                    CAST(m.bd AS INTEGER) AS bd_raw,
                    CASE WHEN m.bd BETWEEN 10 AND 90 THEN CAST(m.bd AS INTEGER) ELSE NULL END
                        AS age_clean,
                    CASE WHEN m.bd BETWEEN 10 AND 90 THEN TRUE ELSE FALSE END AS age_is_valid,
                    COALESCE(NULLIF(LOWER(TRIM(CAST(m.gender AS VARCHAR))), ''), 'unknown')
                        AS gender_clean,
                    CAST(m.registered_via AS INTEGER) AS registered_via,
                    TRY_STRPTIME(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d')::DATE
                        AS registration_date
                FROM read_csv_auto('{members_posix}', sample_size=100000) m
                SEMI JOIN _selected_msno s ON CAST(m.msno AS VARCHAR) = s.msno
            ) TO '{members_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        # 5. Export cleaned, deduplicated transactions.parquet
        txn_cols = (
            "CAST(msno AS VARCHAR) AS msno, "
            "CAST(payment_method_id AS INTEGER) AS payment_method_id, "
            "CAST(payment_plan_days AS INTEGER) AS payment_plan_days, "
            "CAST(plan_list_price AS DOUBLE) AS plan_list_price, "
            "CAST(actual_amount_paid AS DOUBLE) AS actual_amount_paid, "
            "CAST(is_auto_renew AS INTEGER) AS is_auto_renew, "
            "CAST(transaction_date AS VARCHAR) AS transaction_date_raw, "
            "CAST(membership_expire_date AS VARCHAR) AS membership_expire_date_raw, "
            "CAST(is_cancel AS INTEGER) AS is_cancel"
        )
        txn_union = _union_csv_sql(txn_files, txn_cols)
        conn.execute(
            f"""
            COPY (
                WITH raw_txn AS (
                    {txn_union}
                )
                SELECT
                    t.msno,
                    t.payment_method_id,
                    t.payment_plan_days,
                    CASE WHEN t.payment_plan_days > 0 THEN t.payment_plan_days ELSE NULL END
                        AS effective_plan_days,
                    t.plan_list_price,
                    GREATEST(t.actual_amount_paid, 0.0) AS actual_amount_paid,
                    CASE
                        WHEN t.payment_plan_days > 0 AND t.actual_amount_paid >= 0
                        THEN ROUND(t.actual_amount_paid / (t.payment_plan_days / 30.0), 4)
                        ELSE NULL
                    END AS mrr_equivalent,
                    CASE WHEN t.actual_amount_paid = 0 THEN 1 ELSE 0 END AS is_zero_payment,
                    CASE
                        WHEN t.plan_list_price > 0 AND t.actual_amount_paid < t.plan_list_price
                        THEN 1 ELSE 0
                    END AS is_discounted_txn,
                    t.is_auto_renew,
                    TRY_STRPTIME(t.transaction_date_raw, '%Y%m%d')::DATE AS transaction_date,
                    TRY_STRPTIME(t.membership_expire_date_raw, '%Y%m%d')::DATE
                        AS membership_expire_date,
                    t.is_cancel
                FROM raw_txn t
                SEMI JOIN _selected_msno s ON t.msno = s.msno
            ) TO '{txns_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        # 6. Export cleaned user_logs.parquet
        log_cols = (
            "CAST(msno AS VARCHAR) AS msno, "
            "CAST(date AS VARCHAR) AS date_raw, "
            "CAST(num_25 AS INTEGER) AS num_25, "
            "CAST(num_50 AS INTEGER) AS num_50, "
            "CAST(num_75 AS INTEGER) AS num_75, "
            "CAST(num_985 AS INTEGER) AS num_985, "
            "CAST(num_100 AS INTEGER) AS num_100, "
            "CAST(num_unq AS INTEGER) AS num_unq, "
            "CAST(total_secs AS DOUBLE) AS total_secs_raw"
        )
        log_union = _union_csv_sql(log_files, log_cols)
        conn.execute(
            f"""
            COPY (
                WITH raw_logs AS (
                    {log_union}
                )
                SELECT
                    l.msno,
                    TRY_STRPTIME(l.date_raw, '%Y%m%d')::DATE AS log_date,
                    GREATEST(l.num_25, 0) AS num_25,
                    GREATEST(l.num_50, 0) AS num_50,
                    GREATEST(l.num_75, 0) AS num_75,
                    GREATEST(l.num_985, 0) AS num_985,
                    GREATEST(l.num_100, 0) AS num_100,
                    GREATEST(l.num_unq, 0) AS num_unq,
                    (
                        GREATEST(l.num_25, 0) + GREATEST(l.num_50, 0) + GREATEST(l.num_75, 0)
                        + GREATEST(l.num_985, 0) + GREATEST(l.num_100, 0)
                    ) AS total_plays,
                    CASE
                        WHEN (
                            GREATEST(l.num_25, 0) + GREATEST(l.num_50, 0) + GREATEST(l.num_75, 0)
                            + GREATEST(l.num_985, 0) + GREATEST(l.num_100, 0)
                        ) > 0
                        THEN ROUND(
                            CAST(GREATEST(l.num_100, 0) AS DOUBLE) / (
                                GREATEST(l.num_25, 0) + GREATEST(l.num_50, 0)
                                + GREATEST(l.num_75, 0) + GREATEST(l.num_985, 0)
                                + GREATEST(l.num_100, 0)
                            ),
                            4
                        )
                        ELSE NULL
                    END AS completion_rate,
                    l.total_secs_raw,
                    CASE
                        WHEN l.total_secs_raw < 0 THEN NULL
                        WHEN l.total_secs_raw > 86400 THEN 86400.0
                        ELSE ROUND(l.total_secs_raw, 3)
                    END AS total_secs_clean,
                    CASE
                        WHEN l.total_secs_raw < 0 OR l.total_secs_raw > 86400 THEN TRUE
                        ELSE FALSE
                    END AS secs_was_anomalous
                FROM raw_logs l
                SEMI JOIN _selected_msno s ON l.msno = s.msno
            ) TO '{logs_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        # 7. Register Parquet-backed views inside churnmonk.duckdb
        for tbl_name, pq_path in (
            ("labels", labels_pq),
            ("members", members_pq),
            ("transactions", txns_pq),
            ("user_logs", logs_pq),
        ):
            conn.execute(
                f"CREATE OR REPLACE VIEW {tbl_name} AS SELECT * FROM read_parquet('{pq_path.as_posix()}')"
            )

        # 8. Validate data-quality contracts & gather summary counts
        qc_checks = _validate_processed_lake(conn)

        row_counts: dict[str, int] = {}
        for tbl_name in ("labels", "members", "transactions", "user_logs"):
            row_counts[tbl_name] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl_name}").fetchone()[0])

        cleaning_summary = {
            "nullified_ages": int(
                conn.execute("SELECT COUNT(*) FROM members WHERE NOT age_is_valid").fetchone()[0]
            ),
            "unknown_gender_rows": int(
                conn.execute(
                    "SELECT COUNT(*) FROM members WHERE gender_clean = 'unknown'"
                ).fetchone()[0]
            ),
            "nullified_plan_days": int(
                conn.execute(
                    "SELECT COUNT(*) FROM transactions WHERE effective_plan_days IS NULL"
                ).fetchone()[0]
            ),
            "anomalous_secs_rows": int(
                conn.execute(
                    "SELECT COUNT(*) FROM user_logs WHERE secs_was_anomalous"
                ).fetchone()[0]
            ),
        }

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "is_synthetic": is_synthetic,
        "source_dir": str(source_dir),
        "processed_dir": str(out_dir),
        "duckdb_path": str(db_file),
        "total_source_subscribers": total_unique_msno,
        "sampled_subscribers": min(total_unique_msno, limit_subs),
        "row_counts": row_counts,
        "cleaning_summary": cleaning_summary,
        "quality_checks": qc_checks,
    }
    manifest_path = out_dir / "ingestion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Canonical lake ready. Manifest saved to %s", manifest_path)
    return manifest
