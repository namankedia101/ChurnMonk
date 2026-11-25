"""Leak-free Churn Prediction Engine with Probability Calibration, SHAP, and MLflow (Module B).

Trains four candidate models on the historical training snapshot (`split == 'train'`):
  1. Logistic Regression (interpretable linear baseline)
  2. Random Forest (bagged tree baseline)
  3. XGBoost (gradient boosted trees)
  4. LightGBM (leaf-wise gradient boosted trees)

Applies post-hoc Platt calibration strictly on a held-out 20% slice of `train`,
evaluates all models untouched on `oot_val` (out-of-time cohort), selects the
champion by out-of-time PR-AUC, computes aggregated SHAP explanations, versions
the artifact, and materializes `churn_predictions.parquet` + DuckDB view.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.features.builder import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnmonk.models.evaluation import (
    compute_classification_metrics,
    find_optimal_f1_threshold,
)

logger = logging.getLogger("churnmonk.models.churn")


class PlattCalibrator:
    """Serializable Platt (sigmoid) probability calibrator fitted on log-odds.

    Fits a 1D logistic regression on logit(p_raw) using an internal calibration holdout,
    preserving rank order while aligning predicted probabilities with true churn rates.
    """

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        self.is_fitted = False

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        logits = self._to_logit(raw_probs)
        self._lr.fit(logits, np.asarray(y_true, dtype=int))
        self.is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("PlattCalibrator must be fitted before predict_proba.")
        logits = self._to_logit(raw_probs)
        return self._lr.predict_proba(logits)[:, 1]


@dataclass
class ChurnModelBundle:
    """Versioned, self-contained churn inference artifact."""

    model_name: str
    model_version: str
    trained_at_utc: str
    preprocessor: ColumnTransformer
    estimator: Any
    calibrator: PlattCalibrator
    use_calibration: bool
    optimal_threshold: float
    categorical_features: tuple[str, ...]
    numeric_features: tuple[str, ...]
    transformed_feature_names: list[str]
    train_prob_quantiles: dict[str, float]

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[list(self.categorical_features) + list(self.numeric_features)].copy()
        for col in self.categorical_features:
            out[col] = out[col].astype(str)
        for col in self.numeric_features:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        return out

    def predict_proba_raw(self, df: pd.DataFrame) -> np.ndarray:
        x_mat = self.preprocessor.transform(self._prepare_dataframe(df))
        return self.estimator.predict_proba(x_mat)[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_proba_raw(df)
        if self.use_calibration:
            return self.calibrator.predict_proba(raw)
        return raw


def assign_risk_category(prob: float) -> str:
    """Map calibrated 30-day churn probability into business risk tiers."""
    if prob >= 0.35:
        return "Critical"
    if prob >= 0.20:
        return "High"
    if prob >= 0.10:
        return "Medium"
    return "Low"


def _build_preprocessor(
    categorical_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
    scale_numeric: bool,
) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _prepare_frame(
    df: pd.DataFrame,
    cat_cols: tuple[str, ...],
    num_cols: tuple[str, ...],
) -> pd.DataFrame:
    out = df[list(cat_cols) + list(num_cols)].copy()
    for col in cat_cols:
        out[col] = out[col].astype(str)
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _build_candidates(seed: int, n_jobs: int) -> dict[str, tuple[bool, Any]]:
    """Return candidate estimators paired with a flag for whether to scale numerics."""
    return {
        "logistic_regression": (
            True,
            LogisticRegression(C=0.5, max_iter=1000, random_state=seed),
        ),
        "random_forest": (
            False,
            RandomForestClassifier(
                n_estimators=160,
                max_depth=10,
                min_samples_leaf=20,
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        "xgboost": (
            False,
            XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10,
                reg_lambda=2.0,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        "lightgbm": (
            False,
            LGBMClassifier(
                n_estimators=220,
                max_depth=6,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=30,
                reg_lambda=2.0,
                n_jobs=n_jobs,
                random_state=seed,
                verbosity=-1,
            ),
        ),
    }


def _extract_positive_shap(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across versions/estimators into shape (n_samples, n_features)."""
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1], dtype=float)
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _map_transformed_to_source(
    transformed_names: list[str],
    cat_cols: tuple[str, ...],
    num_cols: tuple[str, ...],
) -> list[str]:
    """Map one-hot encoded column names back to their source business feature."""
    num_set = set(num_cols)
    # Sort longest prefix first to prevent partial prefix collisions
    sorted_cats = sorted(cat_cols, key=len, reverse=True)
    mapped: list[str] = []
    for name in transformed_names:
        if name in num_set:
            mapped.append(name)
            continue
        matched = name
        for cat in sorted_cats:
            if name == cat or name.startswith(f"{cat}_"):
                matched = cat
                break
        mapped.append(matched)
    return mapped


def compute_shap_explanations(
    bundle: ChurnModelBundle,
    x_background_df: pd.DataFrame,
    x_explain_df: pd.DataFrame,
    top_k_per_row: int = 3,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compute global feature importance and per-subscriber top SHAP drivers."""
    x_explain_mat = bundle.preprocessor.transform(bundle._prepare_dataframe(x_explain_df))
    model = bundle.estimator
    model_name = bundle.model_name

    shap_matrix: np.ndarray
    if model_name == "logistic_regression":
        bg_sample = x_background_df.sample(
            n=min(500, len(x_background_df)), random_state=42
        )
        x_bg_mat = bundle.preprocessor.transform(bundle._prepare_dataframe(bg_sample))
        explainer = shap.LinearExplainer(model, x_bg_mat)
        shap_matrix = _extract_positive_shap(explainer.shap_values(x_explain_mat))
    else:
        try:
            explainer = shap.TreeExplainer(model)
            shap_matrix = _extract_positive_shap(explainer.shap_values(x_explain_mat))
        except Exception as exc:
            logger.warning(
                "shap.TreeExplainer fallback triggered for %s (%s); using native TreeSHAP",
                model_name,
                exc,
            )
            if isinstance(model, LGBMClassifier):
                contribs = np.asarray(model.predict(x_explain_mat, pred_contrib=True))
                shap_matrix = contribs[:, :-1]
            elif isinstance(model, XGBClassifier):
                import xgboost as xgb

                dmat = xgb.DMatrix(x_explain_mat)
                contribs = model.get_booster().predict(dmat, pred_contribs=True)
                shap_matrix = contribs[:, :-1]
            else:
                raise

    # Aggregate one-hot encoded SHAP values back to original business feature names
    source_map = _map_transformed_to_source(
        bundle.transformed_feature_names,
        bundle.categorical_features,
        bundle.numeric_features,
    )
    unique_sources = list(dict.fromkeys(source_map))
    agg_shap = np.zeros((shap_matrix.shape[0], len(unique_sources)), dtype=float)
    src_to_idx = {src: i for i, src in enumerate(unique_sources)}
    for col_idx, src_name in enumerate(source_map):
        agg_shap[:, src_to_idx[src_name]] += shap_matrix[:, col_idx]

    # Global mean(|SHAP|) importance ranking
    mean_abs = np.abs(agg_shap).mean(axis=0)
    global_order = np.argsort(-mean_abs)
    global_importance = [
        {
            "feature": unique_sources[i],
            "mean_abs_shap": round(float(mean_abs[i]), 5),
        }
        for i in global_order[:15]
    ]

    # Per-subscriber top contributing drivers stored as compact JSON strings
    row_drivers: list[str] = []
    abs_shap = np.abs(agg_shap)
    top_indices = np.argpartition(-abs_shap, kth=min(top_k_per_row, len(unique_sources) - 1), axis=1)[
        :, :top_k_per_row
    ]
    for r_idx in range(agg_shap.shape[0]):
        idxs = top_indices[r_idx]
        idxs = idxs[np.argsort(-abs_shap[r_idx, idxs])]
        drivers = []
        for f_idx in idxs:
            fname = unique_sources[int(f_idx)]
            val = float(agg_shap[r_idx, int(f_idx)])
            raw_val = x_explain_df.iloc[r_idx][fname]
            if pd.isna(raw_val):
                feat_val: Any = None
            elif isinstance(raw_val, (np.integer, int)):
                feat_val = int(raw_val)
            elif isinstance(raw_val, (np.floating, float)):
                feat_val = round(float(raw_val), 3)
            else:
                feat_val = str(raw_val)
            drivers.append(
                {
                    "feature": fname,
                    "value": feat_val,
                    "shap_impact": round(val, 4),
                    "direction": "increases_risk" if val > 0 else "reduces_risk",
                }
            )
        row_drivers.append(json.dumps(drivers))

    return global_importance, row_drivers


def _log_mlflow_run(
    mlruns_dir: Path,
    model_name: str,
    model_version: str,
    metrics: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Log candidate run parameters and out-of-time metrics to local MLflow store."""
    try:
        import mlflow

        mlruns_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
        mlflow.set_experiment("ChurnMonk_Churn_Prediction")
        with mlflow.start_run(run_name=f"{model_name}_{model_version}"):
            mlflow.log_params(params)
            numeric_metrics = {
                k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))
            }
            mlflow.log_metrics(numeric_metrics)
    except Exception as exc:
        logger.warning("MLflow logging skipped for %s due to: %s", model_name, exc)


def train_and_evaluate_churn_models(
    features_parquet: Path | None = None,
    duckdb_path: Path | None = None,
    artifacts_dir: Path | None = None,
    predictions_parquet: Path | None = None,
    enable_mlflow: bool = True,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Train, calibrate, benchmark, explain, and persist ChurnMonk's churn model."""
    cfg = config or get_config()
    feat_path = (features_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    art_dir = (artifacts_dir or cfg.paths.artifacts_dir).resolve()
    pred_pq = (
        predictions_parquet or (cfg.paths.processed_data_dir / "churn_predictions.parquet")
    ).resolve()

    if not feat_path.exists():
        raise FileNotFoundError(
            f"Feature table not found at {feat_path}. Run scripts/build_features.py first."
        )

    df = pd.read_parquet(feat_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    oot_df = df[df["split"] == "oot_val"].reset_index(drop=True)

    if train_df.empty or oot_df.empty:
        raise ValueError("Both 'train' and 'oot_val' splits are required in features.parquet.")

    seed = cfg.compute.random_seed
    n_jobs = cfg.compute.duckdb_threads
    trained_at = datetime.now(timezone.utc)
    model_version = f"v1_{trained_at.strftime('%Y%m%d_%H%M%S')}"

    # Internal 80/20 split strictly within train for leak-free Platt calibration & thresholding
    fit_df, cal_df = train_test_split(
        train_df,
        test_size=0.20,
        stratify=train_df["is_churn"],
        random_state=seed,
    )
    y_fit = fit_df["is_churn"].to_numpy(dtype=int)
    y_cal = cal_df["is_churn"].to_numpy(dtype=int)
    y_oot = oot_df["is_churn"].to_numpy(dtype=int)

    x_fit_df = _prepare_frame(fit_df, CATEGORICAL_FEATURES, NUMERIC_FEATURES)
    x_cal_df = _prepare_frame(cal_df, CATEGORICAL_FEATURES, NUMERIC_FEATURES)
    x_oot_df = _prepare_frame(oot_df, CATEGORICAL_FEATURES, NUMERIC_FEATURES)

    candidates = _build_candidates(seed=seed, n_jobs=n_jobs)
    candidate_results: dict[str, dict[str, Any]] = {}
    fitted_bundles: dict[str, ChurnModelBundle] = {}

    logger.info(
        "Training %s candidate churn models | train_fit=%s | train_cal=%s | oot_val=%s",
        len(candidates),
        f"{len(fit_df):,}",
        f"{len(cal_df):,}",
        f"{len(oot_df):,}",
    )

    for name, (scale_num, estimator) in candidates.items():
        preprocessor = _build_preprocessor(
            CATEGORICAL_FEATURES, NUMERIC_FEATURES, scale_numeric=scale_num
        )
        x_fit_mat = preprocessor.fit_transform(x_fit_df)
        x_cal_mat = preprocessor.transform(x_cal_df)
        x_oot_mat = preprocessor.transform(x_oot_df)
        feat_names = list(preprocessor.get_feature_names_out())

        estimator.fit(x_fit_mat, y_fit)

        cal_raw = estimator.predict_proba(x_cal_mat)[:, 1]
        oot_raw = estimator.predict_proba(x_oot_mat)[:, 1]

        calibrator = PlattCalibrator().fit(cal_raw, y_cal)
        cal_calibrated = calibrator.predict_proba(cal_raw)
        oot_calibrated = calibrator.predict_proba(oot_raw)

        # Keep Platt calibration only if it does not degrade calibration-split Brier score
        raw_cal_brier = float(np.mean((cal_raw - y_cal) ** 2))
        post_cal_brier = float(np.mean((cal_calibrated - y_cal) ** 2))
        use_cal = post_cal_brier <= raw_cal_brier + 1e-4

        final_cal_probs = cal_calibrated if use_cal else cal_raw
        final_oot_probs = oot_calibrated if use_cal else oot_raw
        opt_thresh = find_optimal_f1_threshold(y_cal, final_cal_probs)

        oot_raw_metrics = compute_classification_metrics(y_oot, oot_raw, threshold=opt_thresh)
        oot_final_metrics = compute_classification_metrics(
            y_oot, final_oot_probs, threshold=opt_thresh
        )

        # Baseline quantile reference for future drift monitoring (Phase 9)
        quantiles = {
            f"p{q}": round(float(np.quantile(final_cal_probs, q / 100.0)), 5)
            for q in (10, 25, 50, 75, 90, 95)
        }

        bundle = ChurnModelBundle(
            model_name=name,
            model_version=model_version,
            trained_at_utc=trained_at.isoformat(),
            preprocessor=preprocessor,
            estimator=estimator,
            calibrator=calibrator,
            use_calibration=use_cal,
            optimal_threshold=opt_thresh,
            categorical_features=CATEGORICAL_FEATURES,
            numeric_features=NUMERIC_FEATURES,
            transformed_feature_names=feat_names,
            train_prob_quantiles=quantiles,
        )
        fitted_bundles[name] = bundle
        candidate_results[name] = {
            "use_calibration": use_cal,
            "oot_raw_brier": oot_raw_metrics["brier_score"],
            "oot_raw_ece": oot_raw_metrics["ece_10bin"],
            "oot_metrics": oot_final_metrics,
        }

        logger.info(
            "Model %-20s | OOT PR-AUC=%.4f | ROC-AUC=%.4f | Lift@10%%=%.2fx | Brier=%.5f -> %.5f",
            name,
            oot_final_metrics["pr_auc"],
            oot_final_metrics["roc_auc"],
            oot_final_metrics["lift_at_10pct"],
            oot_raw_metrics["brier_score"],
            oot_final_metrics["brier_score"],
        )

        if enable_mlflow:
            _log_mlflow_run(
                mlruns_dir=art_dir / "mlruns",
                model_name=name,
                model_version=model_version,
                metrics=oot_final_metrics,
                params={
                    "model_name": name,
                    "model_version": model_version,
                    "use_calibration": use_cal,
                    "n_features": len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES),
                    "train_fit_rows": len(fit_df),
                    "oot_val_rows": len(oot_df),
                    "seed": seed,
                },
            )

    # Select champion by out-of-time PR-AUC (primary metric for imbalanced churn)
    champion_name = max(
        candidate_results,
        key=lambda m: candidate_results[m]["oot_metrics"]["pr_auc"],
    )
    champion = fitted_bundles[champion_name]
    logger.info("Selected champion model: %s (%s)", champion_name, model_version)

    # Compute SHAP global importance & per-subscriber drivers on out-of-time cohort
    global_shap, row_drivers = compute_shap_explanations(
        bundle=champion,
        x_background_df=fit_df,
        x_explain_df=oot_df,
        top_k_per_row=3,
    )

    oot_probs = champion.predict_proba(oot_df)
    risk_tiers = [assign_risk_category(float(p)) for p in oot_probs]

    predictions_df = pd.DataFrame(
        {
            "msno": oot_df["msno"].astype(str),
            "as_of_date": oot_df["as_of_date"],
            "split": oot_df["split"].astype(str),
            "is_churn_actual": oot_df["is_churn"].astype(int),
            "churn_probability": np.round(oot_probs, 6),
            "risk_category": risk_tiers,
            "prediction_timestamp": trained_at.isoformat(),
            "top_drivers": row_drivers,
            "model_name": champion_name,
            "model_version": model_version,
        }
    )

    pred_pq.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_parquet(pred_pq, index=False)

    if db_file.exists():
        with duckdb_session(db_path=db_file, config=cfg) as conn:
            conn.execute(
                f"CREATE OR REPLACE VIEW churn_predictions AS "
                f"SELECT * FROM read_parquet('{pred_pq.as_posix()}')"
            )

    # Persist versioned model artifact + evaluation report
    models_dir = art_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_artifact_path = models_dir / "churn_champion.joblib"
    joblib.dump(champion, model_artifact_path)

    risk_summary = (
        predictions_df.groupby("risk_category", as_index=False)
        .agg(
            subscribers=("msno", "count"),
            avg_pred_prob=("churn_probability", "mean"),
            actual_churn_rate=("is_churn_actual", "mean"),
        )
        .to_dict(orient="records")
    )

    report: dict[str, Any] = {
        "generated_at_utc": trained_at.isoformat(),
        "model_version": model_version,
        "champion_model": champion_name,
        "selection_criterion": "oot_val PR-AUC",
        "splits": {
            "train_fit_rows": len(fit_df),
            "train_cal_rows": len(cal_df),
            "oot_val_rows": len(oot_df),
        },
        "candidates": candidate_results,
        "global_shap_top15": global_shap,
        "risk_tier_summary": risk_summary,
        "artifacts": {
            "champion_joblib": str(model_artifact_path),
            "predictions_parquet": str(pred_pq),
        },
    }
    eval_json_path = art_dir / "churn_evaluation.json"
    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    eval_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved model artifact to %s and report to %s", model_artifact_path, eval_json_path)
    return report
