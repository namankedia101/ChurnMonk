"""CLI entrypoint to build ChurnMonk's leakage-free temporal feature table."""

from __future__ import annotations

from churnmonk.config import get_config
from churnmonk.features.builder import build_feature_table
from churnmonk.logging_config import setup_logging


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)

    manifest = build_feature_table(config=cfg)

    print("\n=== ChurnMonk Temporal Feature Store Built ===")
    print(f"Elapsed time     : {manifest['elapsed_seconds']} s")
    print(
        f"Features created : {manifest['n_total_features']} "
        f"({manifest['n_numeric_features']} numeric, "
        f"{manifest['n_categorical_features']} categorical)"
    )
    print(f"Output Parquet   : {manifest['output_parquet']}")
    print("\nTemporal Splits & Leakage Audit:")
    for sp in manifest["splits"]:
        print(
            f"  - {sp['split']:<8} | as_of={sp['as_of_date']} | rows={sp['rows']:>7,} | "
            f"churn={sp['churn_rate'] * 100:>5.2f}% | "
            f"max_txn={sp['max_txn_date_used']} | max_log={sp['max_log_date_used']}"
        )
    print(f"\nAudit Checks (all must be 0): {manifest['audit_checks']}")


if __name__ == "__main__":
    main()
