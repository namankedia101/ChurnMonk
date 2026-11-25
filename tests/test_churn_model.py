"""Unit and end-to-end tests for ChurnMonk Module B (Churn Prediction Engine)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from churnmonk.config import load_config
from churnmonk.data.ingestion import build_canonical_lake
from churnmonk.data.synthetic import SyntheticConfig, generate_synthetic_kkbox_dataset
from churnmonk.features.builder import build_feature_table
from churnmonk.models.churn import train_and_evaluate_churn_models
from churnmonk.models.evaluation import compute_ece, compute_topk_metrics


def test_topk_and_ece_metric_math() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])  # 20% base rate
    y_prob = np.array([0.9, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05])

    topk = compute_topk_metrics(y_true, y_prob, ks=(0.10, 0.20))
    assert topk["precision_at_10pct"] == pytest.approx(1.0)
    assert topk["recall_at_10pct"] == pytest.approx(0.5)
    assert topk["lift_at_10pct"] == pytest.approx(5.0)
    assert topk["precision_at_20pct"] == pytest.approx(1.0)
    assert topk["recall_at_20pct"] == pytest.approx(1.0)

    perfect_ece = compute_ece(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0]), n_bins=5)
    assert perfect_ece == pytest.approx(0.0)


def test_end_to_end_churn_training_calibration_shap_and_reload(tmp_path: Path) -> None:
    syn_dir = tmp_path / "synthetic"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    db_path = proc_dir / "test.duckdb"
    feat_pq = proc_dir / "features.parquet"
    pred_pq = proc_dir / "churn_predictions.parquet"

    generate_synthetic_kkbox_dataset(
        output_dir=syn_dir,
        cfg=SyntheticConfig(n_subscribers=800, seed=99, log_window_days_pre=20),
    )

    cfg = load_config()
    build_canonical_lake(
        source_dir=syn_dir,
        processed_dir=proc_dir,
        duckdb_path=db_path,
        max_subscribers=800,
        config=cfg,
    )
    build_feature_table(
        duckdb_path=db_path,
        output_parquet=feat_pq,
        manifest_path=proc_dir / "feature_manifest.json",
        config=cfg,
    )

    report = train_and_evaluate_churn_models(
        features_parquet=feat_pq,
        duckdb_path=db_path,
        artifacts_dir=art_dir,
        predictions_parquet=pred_pq,
        enable_mlflow=False,
        config=cfg,
    )

    # All 4 candidate models must be benchmarked
    assert set(report["candidates"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }
    champ = report["champion_model"]
    champ_metrics = report["candidates"][champ]["oot_metrics"]
    assert champ_metrics["roc_auc"] > 0.65
    assert champ_metrics["lift_at_10pct"] > 1.5
    assert len(report["global_shap_top15"]) > 0

    # Verify scored predictions contract
    preds = pd.read_parquet(pred_pq)
    required_cols = {
        "msno",
        "as_of_date",
        "split",
        "churn_probability",
        "risk_category",
        "prediction_timestamp",
        "top_drivers",
        "model_version",
    }
    assert required_cols.issubset(preds.columns)
    assert preds["churn_probability"].between(0.0, 1.0).all()
    assert set(preds["risk_category"]).issubset({"Low", "Medium", "High", "Critical"})

    # Verify per-subscriber SHAP drivers parse as valid JSON
    sample_drivers = json.loads(preds["top_drivers"].iloc[0])
    assert len(sample_drivers) == 3
    assert {"feature", "value", "shap_impact", "direction"} == set(sample_drivers[0].keys())

    # Verify serialized champion bundle reloads and reproduces exact predictions
    reloaded = joblib.load(report["artifacts"]["champion_joblib"])
    oot_features = pd.read_parquet(feat_pq)
    oot_features = oot_features[oot_features["split"] == "oot_val"].reset_index(drop=True)
    reloaded_probs = reloaded.predict_proba(oot_features)
    np.testing.assert_allclose(reloaded_probs, preds["churn_probability"].to_numpy(), atol=1e-5)
