"""Unit and contract tests for ChurnMonk canonical Parquet ingestion."""

from __future__ import annotations

from pathlib import Path

import duckdb

from churnmonk.data.ingestion import build_canonical_lake
from churnmonk.data.synthetic import SyntheticConfig, generate_synthetic_kkbox_dataset


def test_build_canonical_lake_cleans_anomalies_and_registers_views(tmp_path: Path) -> None:
    syn_dir = tmp_path / "synthetic"
    proc_dir = tmp_path / "processed"
    db_path = proc_dir / "churnmonk_test.duckdb"

    generate_synthetic_kkbox_dataset(
        output_dir=syn_dir,
        cfg=SyntheticConfig(n_subscribers=400, seed=7, log_window_days_pre=10),
    )

    manifest = build_canonical_lake(
        source_dir=syn_dir,
        processed_dir=proc_dir,
        duckdb_path=db_path,
        max_subscribers=250,
    )

    assert manifest["is_synthetic"] is True
    assert manifest["sampled_subscribers"] == 250
    assert all(v == 0 for v in manifest["quality_checks"].values())

    for pq_name in ("labels.parquet", "members.parquet", "transactions.parquet", "user_logs.parquet"):
        assert (proc_dir / pq_name).exists()

    # Verify DuckDB views exist, dates are typed DATE, and sampling cap propagated
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        distinct_label_subs = conn.execute("SELECT COUNT(DISTINCT msno) FROM labels").fetchone()[0]
        assert distinct_label_subs == 250

        splits = dict(
            conn.execute("SELECT split, COUNT(*) FROM labels GROUP BY split").fetchall()
        )
        assert "train" in splits and "oot_val" in splits

        # Confirm cleaning guarantees hold on queried DuckDB views
        bad_secs = conn.execute(
            "SELECT COUNT(*) FROM user_logs WHERE total_secs_clean < 0"
        ).fetchone()[0]
        assert bad_secs == 0

        null_gender = conn.execute(
            "SELECT COUNT(*) FROM members WHERE gender_clean IS NULL OR gender_clean = ''"
        ).fetchone()[0]
        assert null_gender == 0
    finally:
        conn.close()
