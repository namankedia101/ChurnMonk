"""Unit tests for ChurnMonk Phase 9 Data, Prediction, and GenAI Drift Monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from churnmonk.monitoring.drift import (
    classify_psi_status,
    compute_feature_drift,
    compute_psi,
    summarize_genai_telemetry,
)


def test_psi_detects_stable_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=2000)
    same = rng.normal(loc=10.0, scale=2.0, size=2000)
    shifted = rng.normal(loc=14.0, scale=2.0, size=2000)

    psi_stable = compute_psi(ref, same)
    psi_drift = compute_psi(ref, shifted)

    assert psi_stable < 0.05
    assert classify_psi_status(psi_stable) == "Stable"
    assert psi_drift >= 0.25
    assert classify_psi_status(psi_drift) == "Significant Drift (Retrain)"


def test_compute_feature_drift_ranks_highest_drift_first() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    ref_df = pd.DataFrame(
        {
            "tenure_days": rng.uniform(50, 500, size=n),
            "listening_hours_30d": rng.normal(20.0, 4.0, size=n),
        }
    )
    cur_df = pd.DataFrame(
        {
            "tenure_days": rng.uniform(50, 500, size=n),
            "listening_hours_30d": rng.normal(5.0, 4.0, size=n),  # Sharp engagement drop
        }
    )

    rows = compute_feature_drift(
        ref_df,
        cur_df,
        features=("tenure_days", "listening_hours_30d"),
    )
    assert len(rows) == 2
    assert rows[0]["feature"] == "listening_hours_30d"
    assert rows[0]["status"] == "Significant Drift (Retrain)"
    assert rows[1]["status"] == "Stable"


def test_summarize_genai_telemetry_aggregates_jsonl(tmp_path: Path) -> None:
    tel = tmp_path / "genai_telemetry.jsonl"
    entries = [
        {
            "used_fallback": False,
            "latency_ms": 120.0,
            "input_tokens": 500,
            "output_tokens": 200,
            "estimated_cost_usd": 0.0002,
        },
        {
            "used_fallback": True,
            "latency_ms": 2.0,
            "input_tokens": 300,
            "output_tokens": 100,
            "estimated_cost_usd": 0.0,
        },
    ]
    tel.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    summary = summarize_genai_telemetry(tel)
    assert summary["total_calls"] == 2
    assert summary["fallback_rate_pct"] == 50.0
    assert summary["avg_latency_ms"] == 61.0
    assert summary["total_input_tokens"] == 800
    assert summary["total_output_tokens"] == 300
