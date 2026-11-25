"""Unit and temporal-leakage tests for ChurnMonk Module A analytics marts."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from churnmonk.analytics.kpis import build_analytics_marts
from churnmonk.config import load_config
from churnmonk.data.ingestion import build_canonical_lake


def _write_csv(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def test_analytics_kpis_math_and_strict_temporal_cutoff(tmp_path: Path) -> None:
    """Verify exact KPI formulas and confirm post-cutoff transactions never leak."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    marts_dir = proc_dir / "marts"
    db_path = proc_dir / "test.duckdb"
    raw_dir.mkdir()

    # Two subscribers in train (as_of=2017-02-28): u1 retains, u2 churns -> 50% churn
    _write_csv(
        raw_dir / "train.csv",
        """
        msno,is_churn
        u1,0
        u2,1
        """,
    )
    _write_csv(
        raw_dir / "members_v3.csv",
        """
        msno,city,bd,gender,registered_via,registration_init_time
        u1,1,30,male,7,20160228
        u2,5,25,female,9,20170101
        """,
    )
    # u1 has a 150 NTD Feb txn AND a future 999 NTD March txn (MUST NOT leak into train!)
    # u2 has a 100 NTD Feb txn (30 days -> MRR=100)
    _write_csv(
        raw_dir / "transactions.csv",
        """
        msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,transaction_date,membership_expire_date,is_cancel
        u1,41,30,150,150,1,20170210,20170312,0
        u1,41,30,999,999,1,20170315,20170414,0
        u2,38,30,100,100,0,20170205,20170307,1
        """,
    )
    # Listening logs: u1 listened 3600s (1 hr) in Feb + 7200s in March (March MUST NOT leak)
    _write_csv(
        raw_dir / "user_logs.csv",
        """
        msno,date,num_25,num_50,num_75,num_985,num_100,num_unq,total_secs
        u1,20170220,1,0,0,0,9,8,3600.0
        u1,20170310,0,0,0,0,20,18,7200.0
        u2,20170215,5,0,0,0,5,6,1800.0
        """,
    )

    cfg = load_config()
    build_canonical_lake(
        source_dir=raw_dir,
        processed_dir=proc_dir,
        duckdb_path=db_path,
        max_subscribers=100,
        config=cfg,
    )

    summary = build_analytics_marts(
        duckdb_path=db_path,
        marts_dir=marts_dir,
        summary_output_path=tmp_path / "analytics_summary.json",
        config=cfg,
    )

    assert len(summary["executive_kpis"]) == 1
    kpi = summary["executive_kpis"][0]

    # Exact math verification (150 + 100 = 250 MRR; 999 March txn excluded!)
    assert kpi["eligible_subscribers"] == 2
    assert kpi["churned_subscribers"] == 1
    assert kpi["monthly_churn_rate"] == pytest.approx(0.5)
    assert kpi["renewal_rate"] == pytest.approx(0.5)
    assert kpi["total_mrr"] == pytest.approx(250.0)
    assert kpi["arpu"] == pytest.approx(125.0)
    assert kpi["monthly_contribution_margin"] == pytest.approx(250.0 * cfg.economics.gross_margin)
    assert kpi["churned_monthly_mrr"] == pytest.approx(100.0)

    # Verify March 7200s log did NOT leak into Feb 30d avg (avg of 1.0h and 0.5h = 0.75h)
    assert kpi["avg_listening_hours_30d"] == pytest.approx(0.75)

    # Verify all 6 views are registered and queryable in DuckDB
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        for view_name in (
            "mart_executive_kpis",
            "mart_monthly_trends",
            "mart_cohort_retention",
            "mart_engagement_diagnostics",
            "mart_payment_diagnostics",
            "mart_subscriber_segments",
        ):
            cnt = conn.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()[0]
            assert cnt > 0, f"Expected non-empty view: {view_name}"
    finally:
        conn.close()
