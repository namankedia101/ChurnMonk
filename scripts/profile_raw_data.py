"""CLI entrypoint to profile raw KKBox CSV files using out-of-core DuckDB."""

from __future__ import annotations

import argparse
from pathlib import Path

from churnmonk.config import get_config
from churnmonk.data.profiler import profile_raw_directory
from churnmonk.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile raw KKBox CSV datasets without loading them into Pandas."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override raw CSV directory (defaults to configs/base.yaml paths.raw_data_dir).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to artifacts/raw_profile.json).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    output_path = args.output or (cfg.paths.artifacts_dir / "raw_profile.json")
    report = profile_raw_directory(
        raw_dir=args.raw_dir,
        output_path=output_path,
        config=cfg,
    )

    found_str = ", ".join(report["found_files"]) or "None"
    print("\n=== ChurnMonk Raw Data Profile Summary ===")
    print(f"Directory: {report['raw_data_dir']}")
    print(f"Found CSVs ({len(report['found_files'])}): {found_str}")
    if report["missing_expected_kkbox_files"]:
        missing = ", ".join(report["missing_expected_kkbox_files"])
        print(f"Missing KKBox CSVs: {missing}")

    for tbl in report["tables"]:
        print(
            f"\n[{tbl['filename']}] {tbl['row_count']:,} rows | "
            f"{tbl['column_count']} cols | {tbl['file_size_mb']} MB"
        )
        for col in tbl["columns"]:
            print(
                f"  - {col['name']} ({col['dtype']}): "
                f"nulls={col['null_pct']}% | ~distinct={col['approx_distinct']:,} | "
                f"range=[{col['min_value']} .. {col['max_value']}]"
            )
        if tbl["anomalies"]:
            print(f"  Anomalies: {tbl['anomalies']}")

    if report["msno_overlaps"]:
        print("\n=== Subscriber (msno) Overlap ===")
        for ov in report["msno_overlaps"]:
            print(
                f"  {ov['label_file']} -> {ov['other_file']}: "
                f"{ov['matched_msno']:,}/{ov['label_unique_msno']:,} ({ov['coverage_pct']}%)"
            )

    print(f"\nFull JSON report written to: {output_path}")


if __name__ == "__main__":
    main()
