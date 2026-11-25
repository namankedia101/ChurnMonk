"""CLI entrypoint to build ChurnMonk's cleaned Parquet lake and DuckDB views."""

from __future__ import annotations

import argparse
from pathlib import Path

from churnmonk.config import get_config
from churnmonk.data.ingestion import build_canonical_lake
from churnmonk.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest raw or synthetic KKBox CSVs into ChurnMonk's Parquet lake."
    )
    parser.add_argument(
        "--source",
        choices=("synthetic", "raw"),
        default="synthetic",
        help="Choose data/synthetic (default) or data/raw (real KKBox CSVs).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional explicit path overriding --source.",
    )
    parser.add_argument(
        "--max-subscribers",
        type=int,
        default=None,
        help="Optional subscriber cap for dev slice (defaults to configs/base.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    if args.source_dir is not None:
        src_dir = args.source_dir
    elif args.source == "raw":
        src_dir = cfg.paths.raw_data_dir
    else:
        src_dir = cfg.paths.synthetic_data_dir

    manifest = build_canonical_lake(
        source_dir=src_dir,
        max_subscribers=args.max_subscribers,
        config=cfg,
    )

    print("\n=== ChurnMonk Canonical Lake Built ===")
    print(f"Data source        : {manifest['data_source']} (synthetic={manifest['is_synthetic']})")
    print(f"Subscribers kept   : {manifest['sampled_subscribers']:,} / {manifest['total_source_subscribers']:,}")
    print(f"DuckDB catalog     : {manifest['duckdb_path']}")
    print("\nRow Counts:")
    for tbl, cnt in manifest["row_counts"].items():
        print(f"  - {tbl:<15} {cnt:>10,}")
    print("\nCleaning Actions Logged:")
    for metric, cnt in manifest["cleaning_summary"].items():
        print(f"  - {metric:<22} {cnt:>10,}")
    print("\nQuality Contract Checks (all must be 0):")
    for chk, cnt in manifest["quality_checks"].items():
        print(f"  - {chk:<22} {cnt:>10,}")


if __name__ == "__main__":
    main()
