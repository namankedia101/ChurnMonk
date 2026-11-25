"""CLI entrypoint to train, calibrate, evaluate, and explain ChurnMonk churn models."""

from __future__ import annotations

import argparse

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging
from churnmonk.models.churn import train_and_evaluate_churn_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark ChurnMonk 30-day churn models (Module B)."
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable local MLflow experiment logging.",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    report = train_and_evaluate_churn_models(
        enable_mlflow=not args.no_mlflow,
        config=cfg,
    )

    print("\n=== ChurnMonk Module B — Out-of-Time Model Benchmark (oot_val) ===")
    print(f"Model Version  : {report['model_version']}")
    print(f"Champion Model : {report['champion_model']} (by {report['selection_criterion']})\n")

    header = (
        f"{'Model':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'Lift@10%':>9} "
        f"{'Prec@10%':>9} {'Rec@10%':>8} {'Brier(raw->cal)':>18} {'ECE':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, res in report["candidates"].items():
        m = res["oot_metrics"]
        star = "*" if name == report["champion_model"] else " "
        brier_str = f"{res['oot_raw_brier']:.4f}->{m['brier_score']:.4f}"
        print(
            f"{star}{name:<21} {m['pr_auc']:>8.4f} {m['roc_auc']:>8.4f} "
            f"{m['lift_at_10pct']:>8.2f}x {m['precision_at_10pct']:>9.4f} "
            f"{m['recall_at_10pct']:>8.4f} {brier_str:>18} {m['ece_10bin']:>8.4f}"
        )

    print("\n=== Top 10 Global SHAP Churn Drivers (Champion) ===")
    for rank, item in enumerate(report["global_shap_top15"][:10], start=1):
        print(f"  {rank:>2}. {item['feature']:<28} mean|SHAP| = {item['mean_abs_shap']:.5f}")

    print("\n=== Out-of-Time Risk Tier Calibration Check ===")
    order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    tiers = sorted(report["risk_tier_summary"], key=lambda r: order.get(r["risk_category"], 99))
    for row in tiers:
        print(
            f"  - {row['risk_category']:<10} | subs={int(row['subscribers']):>6,} | "
            f"avg_pred={row['avg_pred_prob'] * 100:>5.2f}% | "
            f"actual_churn={row['actual_churn_rate'] * 100:>5.2f}%"
        )

    print(f"\nChampion joblib     : {report['artifacts']['champion_joblib']}")
    print(f"Predictions Parquet : {report['artifacts']['predictions_parquet']}")


if __name__ == "__main__":
    main()
