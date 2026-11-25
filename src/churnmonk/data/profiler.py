"""Out-of-core DuckDB profiler for raw KKBox CSV datasets.

Performs a single streaming scan per file to compute row counts, schema,
null rates, approximate cardinality, min/max bounds, and cross-table
subscriber (msno) overlap without loading raw files into Pandas memory.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session

logger = logging.getLogger("churnmonk.data.profiler")

EXPECTED_KKBOX_FILES: tuple[str, ...] = (
    "train.csv",
    "train_v2.csv",
    "transactions.csv",
    "transactions_v2.csv",
    "user_logs.csv",
    "user_logs_v2.csv",
    "members_v3.csv",
)


@dataclass(frozen=True)
class ColumnProfile:
    """Summary statistics for a single CSV column."""

    name: str
    dtype: str
    null_count: int
    null_pct: float
    approx_distinct: int
    min_value: str | None
    max_value: str | None


@dataclass(frozen=True)
class TableProfile:
    """Summary statistics for a single raw CSV file."""

    filename: str
    file_size_mb: float
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    anomalies: dict[str, int]


def _quote_ident(name: str) -> str:
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _to_str_or_none(value: Any) -> str | None:
    return None if value is None else str(value)


def _check_kkbox_anomalies(
    conn: duckdb.DuckDBPyConnection,
    csv_posix: str,
    col_names: set[str],
) -> dict[str, int]:
    """Run domain-specific sanity checks for known KKBox data quality quirks."""
    checks: list[tuple[str, str]] = []

    if "bd" in col_names:
        checks.append(
            ("age_bd_lt_10_or_gt_90", "SUM(CASE WHEN bd < 10 OR bd > 90 THEN 1 ELSE 0 END)")
        )
    if "total_secs" in col_names:
        checks.append(("negative_total_secs", "SUM(CASE WHEN total_secs < 0 THEN 1 ELSE 0 END)"))
        checks.append(("gt_24h_total_secs", "SUM(CASE WHEN total_secs > 86400 THEN 1 ELSE 0 END)"))
    if "actual_amount_paid" in col_names:
        checks.append(
            ("negative_amount_paid", "SUM(CASE WHEN actual_amount_paid < 0 THEN 1 ELSE 0 END)")
        )
    if "payment_plan_days" in col_names:
        checks.append(
            ("zero_or_neg_plan_days", "SUM(CASE WHEN payment_plan_days <= 0 THEN 1 ELSE 0 END)")
        )
    if "transaction_date" in col_names and "membership_expire_date" in col_names:
        checks.append(
            (
                "expire_before_txn_date",
                "SUM(CASE WHEN membership_expire_date < transaction_date THEN 1 ELSE 0 END)",
            )
        )

    if not checks:
        return {}

    select_sql = ", ".join(f"COALESCE({expr}, 0)" for _, expr in checks)
    row = conn.execute(
        f"SELECT {select_sql} FROM read_csv_auto('{csv_posix}', sample_size=100000)"
    ).fetchone()
    assert row is not None
    return {name: int(val) for (name, _), val in zip(checks, row, strict=True)}


def profile_csv_file(
    conn: duckdb.DuckDBPyConnection,
    csv_path: Path,
) -> TableProfile:
    """Profile a single CSV file in one streaming aggregation pass."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    csv_posix = csv_path.as_posix()
    file_size_mb = round(csv_path.stat().st_size / (1024 * 1024), 2)

    schema_rows = conn.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{csv_posix}', sample_size=100000)"
    ).fetchall()
    schema: list[tuple[str, str]] = [(str(r[0]), str(r[1])) for r in schema_rows]

    agg_exprs = ["COUNT(*) AS __row_count"]
    for idx, (col_name, _) in enumerate(schema):
        q = _quote_ident(col_name)
        agg_exprs.append(f"COUNT(*) - COUNT({q}) AS __null_{idx}")
        agg_exprs.append(f"APPROX_COUNT_DISTINCT({q}) AS __card_{idx}")
        agg_exprs.append(f"MIN({q}) AS __min_{idx}")
        agg_exprs.append(f"MAX({q}) AS __max_{idx}")

    query = (
        f"SELECT {', '.join(agg_exprs)} "
        f"FROM read_csv_auto('{csv_posix}', sample_size=100000)"
    )
    stats = conn.execute(query).fetchone()
    assert stats is not None

    row_count = int(stats[0])
    columns: list[ColumnProfile] = []

    for idx, (col_name, col_type) in enumerate(schema):
        offset = 1 + idx * 4
        null_count = int(stats[offset])
        approx_distinct = int(stats[offset + 1])
        min_val = _to_str_or_none(stats[offset + 2])
        max_val = _to_str_or_none(stats[offset + 3])
        null_pct = round((null_count / row_count) * 100.0, 2) if row_count > 0 else 0.0

        columns.append(
            ColumnProfile(
                name=col_name,
                dtype=col_type,
                null_count=null_count,
                null_pct=null_pct,
                approx_distinct=approx_distinct,
                min_value=min_val,
                max_value=max_val,
            )
        )

    anomalies = _check_kkbox_anomalies(conn, csv_posix, {name for name, _ in schema})

    return TableProfile(
        filename=csv_path.name,
        file_size_mb=file_size_mb,
        row_count=row_count,
        column_count=len(columns),
        columns=columns,
        anomalies=anomalies,
    )


def compute_msno_overlap(
    conn: duckdb.DuckDBPyConnection,
    label_path: Path,
    other_path: Path,
) -> dict[str, Any]:
    """Compute subscriber coverage of label_path inside other_path via semi-join."""
    label_posix = label_path.as_posix()
    other_posix = other_path.as_posix()

    query = f"""
    WITH label_users AS (
        SELECT DISTINCT msno FROM read_csv_auto('{label_posix}', sample_size=100000)
    ),
    matched AS (
        SELECT l.msno
        FROM label_users l
        SEMI JOIN read_csv_auto('{other_posix}', sample_size=100000) o
        ON l.msno = o.msno
    )
    SELECT
        (SELECT COUNT(*) FROM label_users) AS total_label_users,
        (SELECT COUNT(*) FROM matched) AS matched_users
    """
    row = conn.execute(query).fetchone()
    assert row is not None
    total_users, matched_users = int(row[0]), int(row[1])
    coverage_pct = round((matched_users / total_users) * 100.0, 2) if total_users > 0 else 0.0

    return {
        "label_file": label_path.name,
        "other_file": other_path.name,
        "label_unique_msno": total_users,
        "matched_msno": matched_users,
        "coverage_pct": coverage_pct,
    }


def profile_raw_directory(
    raw_dir: Path | None = None,
    output_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Profile all CSV files in raw_dir and optionally write a JSON summary report."""
    cfg = config or get_config()
    target_dir = raw_dir or cfg.paths.raw_data_dir

    if not target_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {target_dir}")

    found_csvs = sorted(target_dir.glob("*.csv"))
    found_names = {p.name for p in found_csvs}
    missing_expected = [name for name in EXPECTED_KKBOX_FILES if name not in found_names]

    tables: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []

    with duckdb_session(config=cfg) as conn:
        for csv_path in found_csvs:
            logger.info("Profiling %s ...", csv_path.name)
            profile = profile_csv_file(conn, csv_path)
            tables.append(asdict(profile))
            logger.info(
                "Finished %s | rows=%s | cols=%s | size=%.2f MB",
                profile.filename,
                f"{profile.row_count:,}",
                profile.column_count,
                profile.file_size_mb,
            )

        label_files = [p for p in found_csvs if p.name in {"train.csv", "train_v2.csv"}]
        feature_files = [
            p for p in found_csvs if p.name not in {"train.csv", "train_v2.csv"}
        ]
        for lbl in label_files:
            for feat in feature_files:
                logger.info("Checking msno overlap: %s -> %s", lbl.name, feat.name)
                overlaps.append(compute_msno_overlap(conn, lbl, feat))

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_dir": str(target_dir),
        "found_files": [p.name for p in found_csvs],
        "missing_expected_kkbox_files": missing_expected,
        "tables": tables,
        "msno_overlaps": overlaps,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved raw profile report to %s", output_path)

    return report
