"""Causal Inference & Uplift Modeling Engine with Labeled Synthetic RCT (Module E).

IMPORTANT DATA DISCLOSURE:
The public KKBox dataset does not contain randomized retention treatment logs.
This module constructs an explicitly labeled, reproducible Synthetic Randomized
Controlled Trial (RCT) on top of subscriber behavioral features to test and
benchmark causal uplift estimators (S-Learner, T-Learner, X-Learner) and
evaluate targeting policies. Simulated causal effects are strictly separated
from observed historical data and must never be presented as real client results.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.features.builder import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logger = logging.getLogger("churnmonk.models.uplift")

TREATMENT_ARMS: tuple[str, ...] = (
    "control",
    "price_incentive",
    "engagement_nudge",
    "billing_recovery",
)
ACTIVE_ARMS: tuple[str, ...] = ("price_incentive", "engagement_nudge", "billing_recovery")
ARM_PROBS: tuple[float, ...] = (0.34, 0.22, 0.22, 0.22)

# Compact, high-signal feature subset for low-variance CATE estimation on CPU
UPLIFT_NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure_days",
    "latest_mrr",
    "latest_is_auto_renew",
    "latest_is_cancel",
    "cancel_count_30d",
    "zero_pay_count_90d",
    "discount_rate_90d",
    "auto_renew_rate_90d",
    "active_days_7d",
    "active_days_30d",
    "listening_hours_30d",
    "unique_songs_30d",
    "avg_completion_rate_30d",
    "skip_rate_30d",
    "days_since_last_listen",
    "engagement_velocity_14d",
    "active_days_velocity_14d",
    "churn_probability",
)
UPLIFT_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender_clean",
    "latest_payment_method_id",
)


@dataclass(frozen=True)
class SyntheticRCTConfig:
    """Configuration for the labeled 4-arm synthetic RCT data-generating process."""

    seed: int = 42
    test_size: float = 0.40
    # Representative policy evaluation economics for price_incentive arm (NTD)
    policy_eval_fixed_cost: float = 3.0
    policy_eval_cond_discount_rate: float = 0.20


def _build_uplift_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(UPLIFT_NUMERIC_FEATURES)),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False, dtype=np.float64
                            ),
                        ),
                    ]
                ),
                list(UPLIFT_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def _prepare_uplift_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(UPLIFT_NUMERIC_FEATURES) + list(UPLIFT_CATEGORICAL_FEATURES)
    out = df[cols].copy()
    for col in UPLIFT_CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str)
    for col in UPLIFT_NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _base_outcome_classifier(seed: int) -> LGBMClassifier:
    """Shallow, strongly regularized LGBM to avoid CATE variance explosion."""
    return LGBMClassifier(
        n_estimators=110,
        max_depth=3,
        num_leaves=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=80,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=2,
        verbosity=-1,
    )


def compute_structural_ground_truth_cates(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit structural DGP for synthetic RCT retention uplift (Y=1 means retained).

    Documented in docs/EXPERIMENTATION.md. Never passed as model input features.
    """
    p_churn = np.clip(df["churn_probability"].to_numpy(dtype=float), 0.0, 1.0)
    auto_renew = df["latest_is_auto_renew"].to_numpy(dtype=float)
    active_30d = df["active_days_30d"].to_numpy(dtype=float)
    velocity = df["engagement_velocity_14d"].to_numpy(dtype=float)
    unique_songs = df["unique_songs_30d"].to_numpy(dtype=float)
    zero_pay = df["zero_pay_count_90d"].to_numpy(dtype=float)
    cancel_30d = df["cancel_count_30d"].to_numpy(dtype=float)
    mrr = df["effective_monthly_mrr"].to_numpy(dtype=float)

    # 1. Price incentive: persuadable active manual-renewers respond strongly;
    #    disengaged users (Lost Causes) ignore offers; healthy auto-renewers
    #    exhibit a small Sleeping-Dog "cancel reminder" penalty (-0.04).
    persuadable_price = (
        (p_churn >= 0.10) & (p_churn <= 0.45) & (active_30d >= 4) & (cancel_30d == 0)
    )
    high_price_manual = (auto_renew == 0) & (mrr >= 149.0) & (active_30d >= 3)
    sleeping_dog = (auto_renew == 1) & (p_churn < 0.07)
    lost_cause = (active_30d <= 2) | ((cancel_30d > 0) & (active_30d <= 5))

    tau_price = (
        0.01
        + 0.14 * persuadable_price.astype(float)
        + 0.07 * high_price_manual.astype(float)
        - 0.045 * sleeping_dog.astype(float)
        - 0.015 * lost_cause.astype(float)
    )

    # 2. Engagement nudge: strongest on decaying engagement or narrow discovery
    #    among still-reachable users who have not already canceled.
    decaying_reachable = (velocity < 0.85) & (active_30d >= 2) & (active_30d <= 16)
    narrow_discovery = (unique_songs < 70) & (active_30d >= 3) & (p_churn >= 0.08)
    tau_engagement = (
        0.005
        + 0.11 * decaying_reachable.astype(float)
        + 0.06 * narrow_discovery.astype(float)
        - 0.01 * (cancel_30d > 0).astype(float)
    )

    # 3. Billing recovery: highly effective on payment friction (zero-pay history)
    #    and engaged manual-renewers facing renewal friction.
    has_pay_friction = zero_pay > 0
    engaged_manual = (auto_renew == 0) & (active_30d >= 8) & (p_churn >= 0.10)
    tau_billing = (
        0.002
        + 0.22 * has_pay_friction.astype(float)
        + 0.11 * engaged_manual.astype(float)
    )

    # Respect probability bounds: retention probability p_ret = (1 - p_churn) + tau in [0.01, 0.99]
    base_ret = 1.0 - p_churn
    tau_price = np.clip(tau_price, 0.01 - base_ret, 0.99 - base_ret)
    tau_engagement = np.clip(tau_engagement, 0.01 - base_ret, 0.99 - base_ret)
    tau_billing = np.clip(tau_billing, 0.01 - base_ret, 0.99 - base_ret)

    return pd.DataFrame(
        {
            "_true_cate_price_incentive": np.round(tau_price, 5),
            "_true_cate_engagement_nudge": np.round(tau_engagement, 5),
            "_true_cate_billing_recovery": np.round(tau_billing, 5),
        },
        index=df.index,
    )


def generate_synthetic_rct_dataset(
    scored_df: pd.DataFrame,
    rct_cfg: SyntheticRCTConfig | None = None,
) -> pd.DataFrame:
    """Create a labeled 4-arm randomized experiment over scored subscriber profiles."""
    params = rct_cfg or SyntheticRCTConfig()
    rng = np.random.default_rng(params.seed)

    df = scored_df.reset_index(drop=True).copy()
    true_cates = compute_structural_ground_truth_cates(df)

    # Completely randomized treatment assignment independent of covariates X
    arms = rng.choice(TREATMENT_ARMS, size=len(df), p=ARM_PROBS)
    base_ret_prob = np.clip(1.0 - df["churn_probability"].to_numpy(dtype=float), 0.01, 0.99)

    applied_tau = np.zeros(len(df), dtype=float)
    for arm in ACTIVE_ARMS:
        mask = arms == arm
        applied_tau[mask] = true_cates[f"_true_cate_{arm}"].to_numpy()[mask]

    p_ret_realized = np.clip(base_ret_prob + applied_tau, 0.01, 0.99)
    y_retained = (rng.random(len(df)) < p_ret_realized).astype(int)

    df["treatment_arm"] = arms
    df["is_treated"] = (arms != "control").astype(int)
    df["simulated_retained"] = y_retained
    df["simulated_p_ret_realized"] = np.round(p_ret_realized, 5)
    df["is_simulated_rct"] = True

    for col in true_cates.columns:
        df[col] = true_cates[col]

    return df


class SLearner:
    """Single-model meta-learner estimating mu(X, T) with treatment as a feature."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.preprocessor = _build_uplift_preprocessor()
        self.model = _base_outcome_classifier(seed)

    def fit(self, x_df: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "SLearner":
        x_mat = self.preprocessor.fit_transform(_prepare_uplift_frame(x_df))
        t_col = np.asarray(t, dtype=float).reshape(-1, 1)
        self.model.fit(np.hstack([x_mat, t_col]), np.asarray(y, dtype=int))
        return self

    def predict_cate(self, x_df: pd.DataFrame) -> np.ndarray:
        x_mat = self.preprocessor.transform(_prepare_uplift_frame(x_df))
        n = x_mat.shape[0]
        p1 = self.model.predict_proba(np.hstack([x_mat, np.ones((n, 1))]))[:, 1]
        p0 = self.model.predict_proba(np.hstack([x_mat, np.zeros((n, 1))]))[:, 1]
        return p1 - p0


class TLearner:
    """Two-model meta-learner fitting separate outcome models mu_1(X) and mu_0(X)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.preprocessor = _build_uplift_preprocessor()
        self.model_t = _base_outcome_classifier(seed)
        self.model_c = _base_outcome_classifier(seed + 1)

    def fit(self, x_df: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "TLearner":
        x_mat = self.preprocessor.fit_transform(_prepare_uplift_frame(x_df))
        t_arr = np.asarray(t, dtype=int)
        y_arr = np.asarray(y, dtype=int)
        self.model_t.fit(x_mat[t_arr == 1], y_arr[t_arr == 1])
        self.model_c.fit(x_mat[t_arr == 0], y_arr[t_arr == 0])
        return self

    def predict_cate(self, x_df: pd.DataFrame) -> np.ndarray:
        x_mat = self.preprocessor.transform(_prepare_uplift_frame(x_df))
        p1 = self.model_t.predict_proba(x_mat)[:, 1]
        p0 = self.model_c.predict_proba(x_mat)[:, 1]
        return p1 - p0


class XLearner:
    """X-Learner (Kunzel et al., 2019) using imputed treatment effects and propensity blending."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.preprocessor = _build_uplift_preprocessor()
        self.mu_t = _base_outcome_classifier(seed)
        self.mu_c = _base_outcome_classifier(seed + 1)
        self.tau_t = Ridge(alpha=25.0)
        self.tau_c = Ridge(alpha=25.0)
        self.propensity: float = 0.5

    def fit(self, x_df: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "XLearner":
        x_mat = self.preprocessor.fit_transform(_prepare_uplift_frame(x_df))
        t_arr = np.asarray(t, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        mask_t = t_arr == 1
        mask_c = t_arr == 0

        self.propensity = float(np.clip(mask_t.mean(), 0.05, 0.95))

        # Stage 1: fit outcome models on treated and control arms
        self.mu_t.fit(x_mat[mask_t], y_arr[mask_t].astype(int))
        self.mu_c.fit(x_mat[mask_c], y_arr[mask_c].astype(int))

        # Stage 2: impute counterfactual individual treatment effects
        d_treated = y_arr[mask_t] - self.mu_c.predict_proba(x_mat[mask_t])[:, 1]
        d_control = self.mu_t.predict_proba(x_mat[mask_c])[:, 1] - y_arr[mask_c]

        self.tau_t.fit(x_mat[mask_t], d_treated)
        self.tau_c.fit(x_mat[mask_c], d_control)
        return self

    def predict_cate(self, x_df: pd.DataFrame) -> np.ndarray:
        x_mat = self.preprocessor.transform(_prepare_uplift_frame(x_df))
        # Propensity-weighted blend (in an RCT, g(x) = P(T=1) is constant)
        g = self.propensity
        return g * self.tau_c.predict(x_mat) + (1.0 - g) * self.tau_t.predict(x_mat)


def compute_qini_and_auuc(
    y: np.ndarray,
    t: np.ndarray,
    uplift_score: np.ndarray,
) -> dict[str, float]:
    """Compute normalized Radcliffe Qini coefficient, AUUC, and Uplift@K on RCT holdout.

    Curve g(k) = (Y_T(k) - Y_C(k) * N_T(k) / max(N_C(k), 1)) / N_T(N)
    starts at 0 and terminates at the overall empirical ATE.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    scores = np.asarray(uplift_score, dtype=float)
    n = len(y_arr)

    order = np.argsort(-scores, kind="mergesort")
    y_s = y_arr[order]
    t_s = t_arr[order]

    cum_nt = np.cumsum(t_s)
    cum_nc = np.cumsum(1 - t_s)
    cum_yt = np.cumsum(y_s * t_s)
    cum_yc = np.cumsum(y_s * (1 - t_s))

    total_nt = int(cum_nt[-1])
    total_nc = int(cum_nc[-1])
    if total_nt == 0 or total_nc == 0:
        raise ValueError("Both treated and control samples are required to compute Qini.")

    safe_nc = np.maximum(cum_nc, 1)
    gains = (cum_yt - cum_yc * (cum_nt / safe_nc)) / float(total_nt)

    x_axis = np.concatenate([[0.0], np.arange(1, n + 1, dtype=float) / float(n)])
    y_axis = np.concatenate([[0.0], gains])

    auuc = float(np.trapezoid(y_axis, x_axis))
    overall_ate = float(cum_yt[-1] / total_nt - cum_yc[-1] / total_nc)
    random_area = 0.5 * overall_ate
    qini_coeff = auuc - random_area

    metrics: dict[str, float] = {
        "overall_ate": round(overall_ate, 5),
        "auuc": round(auuc, 5),
        "qini_coefficient": round(qini_coeff, 5),
    }

    for k_frac in (0.10, 0.20, 0.30):
        pct = int(round(k_frac * 100))
        top_n = max(1, int(round(n * k_frac)))
        nt_k = int(cum_nt[top_n - 1])
        nc_k = int(cum_nc[top_n - 1])
        if nt_k > 0 and nc_k > 0:
            uplift_k = float(cum_yt[top_n - 1] / nt_k - cum_yc[top_n - 1] / nc_k)
        else:
            uplift_k = 0.0
        metrics[f"uplift_at_{pct}pct"] = round(uplift_k, 5)

    return metrics


def evaluate_targeting_policy(
    test_df: pd.DataFrame,
    score_col_values: np.ndarray,
    target_fraction: float = 0.25,
    fixed_cost: float = 3.0,
    cond_discount_rate: float = 0.20,
) -> dict[str, Any]:
    """Unbiased RCT holdout policy value when targeting top-K fraction by a ranking score."""
    n = len(test_df)
    top_n = max(1, int(round(n * target_fraction)))
    order = np.argsort(-np.asarray(score_col_values, dtype=float), kind="mergesort")
    sel = test_df.iloc[order[:top_n]]

    treated = sel[sel["binary_t"] == 1]
    control = sel[sel["binary_t"] == 0]
    if len(treated) == 0 or len(control) == 0:
        return {"empirical_ate": 0.0, "net_incremental_profit": 0.0}

    p_ret_t = float(treated["simulated_retained"].mean())
    p_ret_c = float(control["simulated_retained"].mean())
    emp_ate = p_ret_t - p_ret_c

    avg_retained_clv = float(sel["retained_clv"].mean())
    avg_mrr = float(sel["effective_monthly_mrr"].mean())
    exp_cost_per_user = fixed_cost + p_ret_t * (cond_discount_rate * avg_mrr)
    exp_profit_per_user = emp_ate * avg_retained_clv - exp_cost_per_user

    return {
        "targeted_subscribers": int(top_n),
        "target_fraction": target_fraction,
        "treated_ret_rate": round(p_ret_t, 4),
        "control_ret_rate": round(p_ret_c, 4),
        "empirical_ate": round(emp_ate, 4),
        "incremental_retained_users": round(emp_ate * top_n, 2),
        "expected_cost_per_user": round(exp_cost_per_user, 2),
        "net_profit_per_targeted_user": round(exp_profit_per_user, 2),
        "total_net_incremental_profit": round(exp_profit_per_user * top_n, 2),
    }


def _assign_uplift_persona(cate_best: float, churn_prob: float) -> str:
    """Classify subscriber into standard causal uplift quadrant."""
    if cate_best >= 0.05:
        return "Persuadable"
    if cate_best <= -0.015:
        return "Sleeping Dog"
    if churn_prob >= 0.20:
        return "Lost Cause"
    return "Sure Thing"


def _make_learner(name: str, seed: int) -> SLearner | TLearner | XLearner:
    if name == "s_learner":
        return SLearner(seed=seed)
    if name == "t_learner":
        return TLearner(seed=seed)
    if name == "x_learner":
        return XLearner(seed=seed)
    raise ValueError(f"Unknown learner: {name}")


def _cross_fit_arm_cates(
    rct_df: pd.DataFrame,
    arm: str,
    learner_name: str,
    seed: int,
    n_splits: int = 3,
) -> np.ndarray:
    """Compute strictly out-of-fold CATE predictions for all subscribers for one arm.

    Prevents in-sample overfitting from biasing downstream Phase 6 budget optimization.
    """
    n_all = len(rct_df)
    oof_cates = np.zeros(n_all, dtype=float)
    arm_mask = rct_df["treatment_arm"].isin(["control", arm]).to_numpy()
    arm_indices = np.where(arm_mask)[0]
    other_indices = np.where(~arm_mask)[0]

    arm_df = rct_df.iloc[arm_indices].reset_index(drop=True)
    t_bin = (arm_df["treatment_arm"] == arm).astype(int).to_numpy()
    y_bin = arm_df["simulated_retained"].to_numpy(dtype=int)
    strat_key = t_bin * 2 + y_bin

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    other_preds = np.zeros((n_splits, len(other_indices)), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(arm_df, strat_key)):
        model = _make_learner(learner_name, seed=seed + fold_idx * 10)
        model.fit(arm_df.iloc[tr_idx], t_bin[tr_idx], y_bin[tr_idx])
        oof_cates[arm_indices[va_idx]] = model.predict_cate(arm_df.iloc[va_idx])
        if len(other_indices) > 0:
            other_preds[fold_idx] = model.predict_cate(rct_df.iloc[other_indices])

    if len(other_indices) > 0:
        oof_cates[other_indices] = other_preds.mean(axis=0)

    return oof_cates


def run_uplift_pipeline(
    features_parquet: Path | None = None,
    clv_parquet: Path | None = None,
    duckdb_path: Path | None = None,
    rct_output_parquet: Path | None = None,
    scores_output_parquet: Path | None = None,
    eval_output_json: Path | None = None,
    rct_cfg: SyntheticRCTConfig | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Execute Module E: Synthetic RCT generation, S/T/X benchmarking, and cross-fit scoring."""
    cfg = config or get_config()
    params = rct_cfg or SyntheticRCTConfig(seed=cfg.compute.random_seed)

    feat_pq = (features_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    clv_pq = (
        clv_parquet or (cfg.paths.processed_data_dir / "clv_intelligence.parquet")
    ).resolve()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    rct_pq = (
        rct_output_parquet or (cfg.paths.processed_data_dir / "synthetic_rct.parquet")
    ).resolve()
    scores_pq = (
        scores_output_parquet or (cfg.paths.processed_data_dir / "uplift_scores.parquet")
    ).resolve()
    eval_json = (
        eval_output_json or (cfg.paths.artifacts_dir / "uplift_evaluation.json")
    ).resolve()

    if not feat_pq.exists() or not clv_pq.exists():
        raise FileNotFoundError(
            "Both features.parquet and clv_intelligence.parquet are required. "
            "Run Phase 3 and Phase 4 first."
        )

    all_feat_cols = list(
        dict.fromkeys(
            ["msno", "as_of_date", "split"] + list(CATEGORICAL_FEATURES) + list(NUMERIC_FEATURES)
        )
    )
    feats = pd.read_parquet(feat_pq, columns=all_feat_cols)
    clv_cols = [
        "msno",
        "as_of_date",
        "split",
        "churn_probability",
        "risk_category",
        "effective_monthly_mrr",
        "retained_clv",
        "forward_clv",
        "value_tier",
        "value_risk_segment",
    ]
    clv = pd.read_parquet(clv_pq, columns=clv_cols)
    merged = clv.merge(feats, on=["msno", "as_of_date", "split"], how="inner")

    logger.info("Generating labeled 4-arm Synthetic RCT on %s subscribers ...", f"{len(merged):,}")
    rct_df = generate_synthetic_rct_dataset(merged, rct_cfg=params)

    # Randomization covariate balance check across all 4 arms
    balance_table = (
        rct_df.groupby("treatment_arm", as_index=False)
        .agg(
            subscribers=("msno", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            avg_mrr=("effective_monthly_mrr", "mean"),
            avg_retained_clv=("retained_clv", "mean"),
            avg_active_days_30d=("active_days_30d", "mean"),
            observed_retention_rate=("simulated_retained", "mean"),
        )
        .to_dict(orient="records")
    )

    # Flagship benchmark: price_incentive vs. control on strict 60/40 RCT holdout
    flagship_df = rct_df[rct_df["treatment_arm"].isin(["control", "price_incentive"])].copy()
    flagship_df["binary_t"] = (flagship_df["treatment_arm"] == "price_incentive").astype(int)
    strat = flagship_df["binary_t"] * 2 + flagship_df["simulated_retained"]

    tr_df, te_df = train_test_split(
        flagship_df,
        test_size=params.test_size,
        stratify=strat,
        random_state=params.seed,
    )
    t_tr = tr_df["binary_t"].to_numpy(dtype=int)
    y_tr = tr_df["simulated_retained"].to_numpy(dtype=int)
    t_te = te_df["binary_t"].to_numpy(dtype=int)
    y_te = te_df["simulated_retained"].to_numpy(dtype=int)

    learner_benchmarks: dict[str, dict[str, Any]] = {}
    te_cates_by_learner: dict[str, np.ndarray] = {}

    for learner_name in ("s_learner", "t_learner", "x_learner"):
        model = _make_learner(learner_name, seed=params.seed)
        model.fit(tr_df, t_tr, y_tr)
        pred_cate = model.predict_cate(te_df)
        te_cates_by_learner[learner_name] = pred_cate

        qini_metrics = compute_qini_and_auuc(y=y_te, t=t_te, uplift_score=pred_cate)
        policy_25 = evaluate_targeting_policy(
            test_df=te_df,
            score_col_values=pred_cate,
            target_fraction=0.25,
            fixed_cost=params.policy_eval_fixed_cost,
            cond_discount_rate=params.policy_eval_cond_discount_rate,
        )
        learner_benchmarks[learner_name] = {
            "qini_metrics": qini_metrics,
            "policy_at_25pct": policy_25,
        }
        logger.info(
            "Uplift %-10s | Qini=%.5f | AUUC=%.5f | Uplift@20%%=%.4f | Policy25%% Profit=%.2f",
            learner_name,
            qini_metrics["qini_coefficient"],
            qini_metrics["auuc"],
            qini_metrics["uplift_at_20pct"],
            policy_25["total_net_incremental_profit"],
        )

    champion_learner = max(
        learner_benchmarks,
        key=lambda m: learner_benchmarks[m]["qini_metrics"]["qini_coefficient"],
    )

    # Compare champion uplift targeting vs. naive Churn-Risk-Only & Random on RCT holdout
    rng_eval = np.random.default_rng(params.seed + 99)
    policy_comparison = {
        "random_25pct": evaluate_targeting_policy(
            te_df,
            rng_eval.random(len(te_df)),
            target_fraction=0.25,
            fixed_cost=params.policy_eval_fixed_cost,
            cond_discount_rate=params.policy_eval_cond_discount_rate,
        ),
        "churn_risk_only_25pct": evaluate_targeting_policy(
            te_df,
            te_df["churn_probability"].to_numpy(),
            target_fraction=0.25,
            fixed_cost=params.policy_eval_fixed_cost,
            cond_discount_rate=params.policy_eval_cond_discount_rate,
        ),
        f"uplift_{champion_learner}_25pct": learner_benchmarks[champion_learner]["policy_at_25pct"],
    }

    # Evaluate champion learner across all 3 active arms on 60/40 holdout
    arm_evaluations: dict[str, dict[str, float]] = {}
    for arm in ACTIVE_ARMS:
        sub = rct_df[rct_df["treatment_arm"].isin(["control", arm])].copy()
        sub["binary_t"] = (sub["treatment_arm"] == arm).astype(int)
        sub_tr, sub_te = train_test_split(
            sub,
            test_size=params.test_size,
            stratify=sub["binary_t"] * 2 + sub["simulated_retained"],
            random_state=params.seed,
        )
        m_arm = _make_learner(champion_learner, seed=params.seed)
        m_arm.fit(
            sub_tr,
            sub_tr["binary_t"].to_numpy(dtype=int),
            sub_tr["simulated_retained"].to_numpy(dtype=int),
        )
        arm_pred = m_arm.predict_cate(sub_te)
        arm_evaluations[arm] = compute_qini_and_auuc(
            y=sub_te["simulated_retained"].to_numpy(dtype=int),
            t=sub_te["binary_t"].to_numpy(dtype=int),
            uplift_score=arm_pred,
        )

    # Strictly out-of-fold 3-fold cross-fitted CATE scores for all subscribers (Phase 6 input)
    scores_df = pd.DataFrame(
        {
            "msno": rct_df["msno"].astype(str),
            "as_of_date": rct_df["as_of_date"],
            "split": rct_df["split"].astype(str),
            "churn_probability": rct_df["churn_probability"],
            "retained_clv": rct_df["retained_clv"],
            "effective_monthly_mrr": rct_df["effective_monthly_mrr"],
            "value_risk_segment": rct_df["value_risk_segment"],
            "is_simulated_rct": True,
            "uplift_model": champion_learner,
        }
    )

    for arm in ACTIVE_ARMS:
        oof = _cross_fit_arm_cates(
            rct_df=rct_df,
            arm=arm,
            learner_name=champion_learner,
            seed=params.seed,
            n_splits=3,
        )
        scores_df[f"cate_{arm}"] = np.round(oof, 6)

    cate_matrix = scores_df[[f"cate_{a}" for a in ACTIVE_ARMS]].to_numpy()
    best_idx = np.argmax(cate_matrix, axis=1)
    best_cate = np.max(cate_matrix, axis=1)
    scores_df["best_archetype"] = [
        ACTIVE_ARMS[i] if best_cate[r] > 0.0 else "control" for r, i in enumerate(best_idx)
    ]
    scores_df["best_predicted_cate"] = np.round(best_cate, 6)
    scores_df["uplift_persona"] = [
        _assign_uplift_persona(float(c), float(p))
        for c, p in zip(
            scores_df["best_predicted_cate"], scores_df["churn_probability"], strict=True
        )
    ]

    # Segment-level heterogeneity summary (for Screen 5 Experimentation)
    persona_summary = (
        scores_df.groupby("uplift_persona", as_index=False)
        .agg(
            subscribers=("msno", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            avg_retained_clv=("retained_clv", "mean"),
            avg_cate_price=("cate_price_incentive", "mean"),
            avg_cate_engagement=("cate_engagement_nudge", "mean"),
            avg_cate_billing=("cate_billing_recovery", "mean"),
        )
        .to_dict(orient="records")
    )

    # Persist synthetic RCT table & cross-fitted uplift scores
    rct_pq.parent.mkdir(parents=True, exist_ok=True)
    rct_keep_cols = [
        "msno",
        "as_of_date",
        "split",
        "treatment_arm",
        "is_treated",
        "simulated_retained",
        "churn_probability",
        "effective_monthly_mrr",
        "retained_clv",
        "value_risk_segment",
        "is_simulated_rct",
        "_true_cate_price_incentive",
        "_true_cate_engagement_nudge",
        "_true_cate_billing_recovery",
    ]
    rct_df[rct_keep_cols].to_parquet(rct_pq, index=False)
    scores_df.to_parquet(scores_pq, index=False)

    if db_file.exists():
        with duckdb_session(db_path=db_file, config=cfg) as conn:
            conn.execute(
                f"CREATE OR REPLACE VIEW synthetic_rct AS "
                f"SELECT * FROM read_parquet('{rct_pq.as_posix()}')"
            )
            conn.execute(
                f"CREATE OR REPLACE VIEW uplift_scores AS "
                f"SELECT * FROM read_parquet('{scores_pq.as_posix()}')"
            )

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_simulated_rct": True,
        "simulation_disclosure": (
            "ALL treatment assignments and causal outcomes in Module E are from a "
            "labeled Synthetic RCT layered on subscriber profiles. Do not represent "
            "simulated causal gains as measured commercial outcomes."
        ),
        "champion_learner": champion_learner,
        "selection_criterion": "RCT holdout Qini coefficient on price_incentive arm",
        "rct_balance_check": balance_table,
        "flagship_price_incentive_benchmark": learner_benchmarks,
        "policy_comparison_25pct": policy_comparison,
        "all_arms_champion_metrics": arm_evaluations,
        "uplift_persona_summary": persona_summary,
        "artifacts": {
            "synthetic_rct_parquet": str(rct_pq),
            "uplift_scores_parquet": str(scores_pq),
        },
    }

    eval_json.parent.mkdir(parents=True, exist_ok=True)
    eval_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved uplift scores to %s and evaluation to %s", scores_pq, eval_json)
    return report
