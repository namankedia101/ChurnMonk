"""CLI entrypoint to generate a reproducible KKBox-schema synthetic dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from churnmonk.config import get_config
from churnmonk.data.synthetic import SyntheticConfig, generate_synthetic_kkbox_dataset
from churnmonk.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic KKBox-schema CSV files into data/synthetic/."
    )
    parser.add_argument(
        "--subscribers",
        type=int,
        default=20_000,
        help="Number of synthetic subscribers to generate (default: 20000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to configs/base.yaml paths.synthetic_data_dir).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    out_dir = args.output_dir or cfg.paths.synthetic_data_dir
    syn_cfg = SyntheticConfig(n_subscribers=args.subscribers, seed=args.seed)
    meta = generate_synthetic_kkbox_dataset(output_dir=out_dir, cfg=syn_cfg)

    print("\n=== ChurnMonk Synthetic Dataset Generated ===")
    print(f"Output directory : {out_dir}")
    print(f"Subscribers      : {meta['n_subscribers']:,}")
    print(f"train.csv churn  : {meta['train_churn_rate'] * 100:.2f}%")
    print(f"train_v2 churn   : {meta['train_v2_churn_rate'] * 100:.2f}%")
    for fname, count in meta["row_counts"].items():
        print(f"  - {fname:<22} {count:>10,} rows")


if __name__ == "__main__":
    main()
