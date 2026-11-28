"""Container-safe startup script for the ChurnMonk FastAPI backend.

Checks whether the processed DuckDB lake and optimizer artifacts exist.
If missing (e.g., on a fresh Docker container boot), automatically builds
the license-safe synthetic demo dataset end-to-end before launching Uvicorn.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys

import uvicorn

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging

logger = logging.getLogger("churnmonk.start_api")


def ensure_demo_artifacts() -> None:
    """Bootstrap license-safe synthetic artifacts if the container volume is empty."""
    cfg = get_config()
    db_ready = cfg.paths.duckdb_path.exists()
    opt_ready = (cfg.paths.artifacts_dir / "optimization_summary.json").exists()
    rag_ready = (cfg.paths.artifacts_dir / "rag_index.joblib").exists()

    if db_ready and opt_ready and rag_ready:
        logger.info("Existing ChurnMonk lake and artifacts detected; skipping bootstrap.")
        return

    n_subs = os.getenv("CHURNMONK_DEMO_SUBSCRIBERS", "5000")
    budget = os.getenv("CHURNMONK_DEMO_BUDGET", "25000")
    logger.info(
        "Bootstrapping fresh synthetic demo lake | subscribers=%s | budget=%s",
        n_subs,
        budget,
    )
    cmd = [
        sys.executable,
        str(cfg.project_root / "scripts" / "run_all.py"),
        "--source",
        "synthetic",
        "--subscribers",
        str(n_subs),
        "--budget",
        str(budget),
        "--no-mlflow",
        "--genai-provider",
        "mock",
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    ensure_demo_artifacts()

    host = os.getenv("CHURNMONK_API_HOST", "0.0.0.0")
    port = int(os.getenv("PORT") or os.getenv("CHURNMONK_API_PORT", "8000"))
    logger.info("Starting ChurnMonk FastAPI server on %s:%s", host, port)
    uvicorn.run("churnmonk.api.main:app", host=host, port=port)


if __name__ == "__main__":
    main()
