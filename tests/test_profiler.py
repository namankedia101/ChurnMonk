"""Unit tests for the out-of-core DuckDB raw data profiler."""

from __future__ import annotations

import json
from pathlib import Path

from churnmonk.data.profiler import profile_raw_directory


def _write_csv(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def test_profile_raw_directory_stats_anomalies_and_overlap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    _write_csv(
        raw_dir / "train_v2.csv",
        """
        msno,is_churn
        u1,0
        u2,1
        u3,0
        """,
    )
    _write_csv(
        raw_dir / "members_v3.csv",
        """
        msno,city,bd,gender
        u1,1,28,male
        u2,5,-5,
        u4,13,120,female
        """,
    )
    _write_csv(
        raw_dir / "user_logs_v2.csv",
        """
        msno,date,num_100,total_secs
        u1,20170301,10,2400.5
        u2,20170302,0,-15.0
        """,
    )

    out_json = tmp_path / "artifacts" / "raw_profile.json"
    report = profile_raw_directory(raw_dir=raw_dir, output_path=out_json)

    assert out_json.exists()
    persisted = json.loads(out_json.read_text(encoding="utf-8"))
    assert persisted["found_files"] == ["members_v3.csv", "train_v2.csv", "user_logs_v2.csv"]

    tables_by_name = {t["filename"]: t for t in report["tables"]}

    members = tables_by_name["members_v3.csv"]
    assert members["row_count"] == 3
    assert members["anomalies"]["age_bd_lt_10_or_gt_90"] == 2
    gender_col = next(c for c in members["columns"] if c["name"] == "gender")
    assert gender_col["null_count"] == 1

    logs = tables_by_name["user_logs_v2.csv"]
    assert logs["anomalies"]["negative_total_secs"] == 1

    overlap_by_other = {o["other_file"]: o for o in report["msno_overlaps"]}
    assert overlap_by_other["members_v3.csv"]["matched_msno"] == 2
    assert overlap_by_other["members_v3.csv"]["label_unique_msno"] == 3
    assert overlap_by_other["user_logs_v2.csv"]["coverage_pct"] == 66.67


def test_profile_empty_directory_succeeds(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()

    report = profile_raw_directory(raw_dir=empty_dir)
    assert report["found_files"] == []
    assert report["tables"] == []
    assert len(report["missing_expected_kkbox_files"]) == 7
