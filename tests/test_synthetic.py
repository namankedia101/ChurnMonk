"""Tests for the KKBox-schema synthetic dataset generator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from churnmonk.data.profiler import EXPECTED_KKBOX_FILES, profile_raw_directory
from churnmonk.data.synthetic import SyntheticConfig, generate_synthetic_kkbox_dataset


def test_synthetic_generator_matches_kkbox_schema_and_cutoffs(tmp_path: Path) -> None:
    out_dir = tmp_path / "synthetic"
    cfg = SyntheticConfig(n_subscribers=500, seed=123, log_window_days_pre=15)
    meta = generate_synthetic_kkbox_dataset(output_dir=out_dir, cfg=cfg)

    assert meta["is_synthetic"] is True
    for fname in EXPECTED_KKBOX_FILES:
        assert (out_dir / fname).exists(), f"Missing generated file: {fname}"

    # Verify strict temporal boundaries matching KKBox competition cutoffs
    txn_v1 = pd.read_csv(out_dir / "transactions.csv")
    txn_v2 = pd.read_csv(out_dir / "transactions_v2.csv")
    logs_v1 = pd.read_csv(out_dir / "user_logs.csv")
    logs_v2 = pd.read_csv(out_dir / "user_logs_v2.csv")

    assert int(txn_v1["transaction_date"].max()) <= 20170228
    assert int(txn_v2["transaction_date"].min()) >= 20170301
    assert int(txn_v2["transaction_date"].max()) <= 20170331
    assert int(logs_v1["date"].max()) <= 20170228
    assert int(logs_v2["date"].min()) >= 20170301
    assert int(logs_v2["date"].max()) <= 20170331

    # Verify our DuckDB profiler scans the synthetic dataset cleanly
    report = profile_raw_directory(raw_dir=out_dir)
    assert report["missing_expected_kkbox_files"] == []
    assert len(report["tables"]) == 7
    assert len(report["msno_overlaps"]) == 10
