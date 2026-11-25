"""Unit and counterfactual temporal-leakage tests for ChurnMonk feature builder."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from churnmonk.config import load_config
from churnmonk.data.ingestion import build_canonical_lake
from churnmonk.features.builder import ALL_FEATURES, NUMERIC_FEATURES, build_feature_table


def _write_csv(path: Path, text: str) -> None:
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def _build_fixture(base_dir: Path, future_txn_paid: int, future_log_secs: float) -> pd.DataFrame:
    raw_dir = base_dir / "raw"
    proc_dir = base_dir / "processed"
    db_path = proc_dir / "test.duckdb"
    raw_dir.mkdir(parents=True)

    _write_csv(
        raw_dir / "train.csv",
        """
        msno,is_churn
        u1,0
        u2,1
        """,
    )
    _write_csv(
        raw_dir / "train_v2.csv",
        """
        msno,is_churn
        u1,0
        """,
    )
    _write_csv(
        raw_dir / "members_v3.csv",
        """
        msno,city,bd,gender,registered_via,registration_init_time
        u1,1,30,male,7,20160101
        u2,5,-10,,9,20170115
        """,
    )
    # u1 has a Feb txn AND a March txn whose amount we mutate in the counterfactual run.
    _write_csv(
        raw_dir / "transactions.csv",
        f"""
        msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,transaction_date,membership_expire_date,is_cancel
        u1,41,30,149,149,1,20170210,20170312,0
        u1,41,30,149,{future_txn_paid},0,20170315,20170414,1
        u2,38,30,99,99,0,20170201,20170303,0
        """,
    )
    # u1 has Feb + March listening logs; u2 has ZERO listening logs (tests no row drops).
    _write_csv(
        raw_dir / "user_logs.csv",
        f"""
        msno,date,num_25,num_50,num_75,num_985,num_100,num_unq,total_secs
        u1,20170220,2,0,0,0,8,7,3600.0
        u1,20170310,1,0,0,0,20,18,{future_log_secs}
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
    build_feature_table(
        duckdb_path=db_path,
        output_parquet=proc_dir / "features.parquet",
        manifest_path=proc_dir / "feature_manifest.json",
        config=cfg,
    )
    return pd.read_parquet(proc_dir / "features.parquet")


def test_counterfactual_future_mutation_causes_zero_train_leakage(tmp_path: Path) -> None:
    """Mutating March events must produce bit-for-bit identical February (train) features."""
    df_a = _build_fixture(tmp_path / "run_a", future_txn_paid=149, future_log_secs=1800.0)
    df_b = _build_fixture(tmp_path / "run_b", future_txn_paid=9999, future_log_secs=50000.0)

    train_a = df_a[df_a["split"] == "train"].sort_values("msno").reset_index(drop=True)
    train_b = df_b[df_b["split"] == "train"].sort_values("msno").reset_index(drop=True)

    # All 38+ feature columns must be identical for train split despite massive March changes
    pd.testing.assert_frame_equal(train_a[list(ALL_FEATURES)], train_b[list(ALL_FEATURES)])

    # Meanwhile, oot_val (2017-03-31) MUST reflect the mutated March transaction & listening log
    oot_a = df_a[df_a["split"] == "oot_val"].iloc[0]
    oot_b = df_b[df_b["split"] == "oot_val"].iloc[0]
    assert oot_a["latest_amount_paid"] != oot_b["latest_amount_paid"]
    assert oot_a["listening_hours_30d"] != oot_b["listening_hours_30d"]


def test_zero_activity_subscriber_preserved_and_finite_numerics(tmp_path: Path) -> None:
    """Subscribers with zero listening logs must remain in the feature table with finite values."""
    df = _build_fixture(tmp_path / "run_schema", future_txn_paid=149, future_log_secs=1800.0)

    # 2 train rows + 1 oot_val row = 3 total rows (u2 with 0 logs was NOT dropped)
    assert len(df) == 3
    u2 = df[(df["msno"] == "u2") & (df["split"] == "train")].iloc[0]
    assert u2["has_listening_30d"] == 0
    assert u2["active_days_30d"] == 0
    assert u2["days_since_last_listen"] == 999

    for col in NUMERIC_FEATURES:
        assert col in df.columns
        non_null = df[col].dropna().to_numpy(dtype=float)
        assert np.all(np.isfinite(non_null)), f"Non-finite values found in {col}"
