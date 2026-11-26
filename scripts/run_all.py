"""One-command reproducible end-to-end pipeline runner for ChurnMonk.

Executes all stages sequentially so a fresh local checkout, Docker container,
or GitHub Actions CI runner can boot a complete working platform in seconds:
  1. Synthetic dataset generation (when --source synthetic)
  2. Canonical DuckDB ingestion & Parquet lake
  3. Module A analytical marts
  4. Module B temporal feature store
  5. Module B calibrated churn model + SHAP
  6. Module C forward CLV & Revenue at Risk
  7. Module E labeled Synthetic RCT & X/T/S-Learner uplift
  8. Modules D & F MILP profitability optimizer
  9. Module G RAG index & GenAI evaluation harness
 10. Phase 9 data, prediction & GenAI drift monitoring
"""

from __future__ import annotations

import argparse
import time

from churnmonk.analytics.kpis import build_analytics_marts
from churnmonk.config import get_config
from churnmonk.data.ingestion import build_canonical_lake
from churnmonk.data.synthetic import SyntheticConfig, generate_synthetic_kkbox_dataset
from churnmonk.features.builder import build_feature_table
from churnmonk.genai.evaluation import run_genai_evaluation
from churnmonk.logging_config import setup_logging
from churnmonk.models.churn import train_and_evaluate_churn_models
from churnmonk.models.clv import build_clv_intelligence
from churnmonk.models.uplift import run_uplift_pipeline
from churnmonk.monitoring.drift import run_monitoring_report
from churnmonk.optimization.optimizer import run_optimization_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete ChurnMonk end-to-end intelligence pipeline."
    )
    parser.add_argument(
        "--source",
        choices=("synthetic", "raw"),
        default="synthetic",
        help="Use license-safe synthetic generator (default) or local raw KKBox CSVs.",
    )
    parser.add_argument(
        "--subscribers",
        type=int,
        default=20_000,
        help="Synthetic subscriber count when --source synthetic (default: 20000).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=50_000.0,
        help="Retention budget cap for MILP optimizer (default: 50000.0).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable local MLflow experiment logging (useful for fast CI runs).",
    )
    parser.add_argument(
        "--genai-provider",
        choices=("gemini", "openai", "groq", "mock"),
        default="mock",
        help="LLM provider for pipeline evaluation step (default: mock for zero-cost boot).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    t0 = time.perf_counter()
    print("\n=== ChurnMonk End-to-End Pipeline Boot ===")

    if args.source == "synthetic":
        src_dir = cfg.paths.synthetic_data_dir
        generate_synthetic_kkbox_dataset(
            output_dir=src_dir,
            cfg=SyntheticConfig(n_subscribers=args.subscribers, seed=cfg.compute.random_seed),
        )
    else:
        src_dir = cfg.paths.raw_data_dir

    build_canonical_lake(source_dir=src_dir, config=cfg)
    build_analytics_marts(
        summary_output_path=cfg.paths.artifacts_dir / "analytics_summary.json",
        config=cfg,
    )
    build_feature_table(config=cfg)
    churn_rep = train_and_evaluate_churn_models(
        enable_mlflow=not args.no_mlflow,
        config=cfg,
    )
    clv_rep = build_clv_intelligence(config=cfg)
    upl_rep = run_uplift_pipeline(config=cfg)
    opt_rep = run_optimization_pipeline(budget=args.budget, config=cfg)
    genai_rep = run_genai_evaluation(config=cfg, provider_override=args.genai_provider)
    mon_rep = run_monitoring_report(config=cfg)

    elapsed = round(time.perf_counter() - t0, 2)
    cur = cfg.economics.currency
    milp = opt_rep["milp_summary"]
    print("\n=== ChurnMonk End-to-End Pipeline Complete ===")
    print(f"Elapsed Time        : {elapsed} s")
    print(f"Champion Churn      : {churn_rep['champion_model']} ({churn_rep['model_version']})")
    print(
        f"Contrib at Risk     : "
        f"{clv_rep['portfolio_totals']['total_contribution_at_risk']:,.2f} {cur}"
    )
    print(f"Champion Uplift     : {upl_rep['champion_learner']} [Simulated RCT]")
    print(
        f"MILP Net Profit     : {milp['expected_net_profit']:,.2f} {cur} "
        f"(ROI {milp['campaign_roi_pct']:.1f}%)"
    )
    print(
        f"GenAI SQL Safety    : "
        f"{genai_rep['summary_metrics']['copilot_sql_safety_rate'] * 100:.1f}%"
    )
    print(f"Monitoring Status   : {mon_rep['overall_status']}")


if __name__ == "__main__":
    main()
