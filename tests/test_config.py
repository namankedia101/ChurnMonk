"""Smoke and validation tests for ChurnMonk configuration and logging."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from churnmonk import __version__
from churnmonk.config import EconomicsConfig, EnvSettings, load_config
from churnmonk.logging_config import setup_logging


def test_package_version_is_set() -> None:
    assert __version__ == "0.1.0"


def test_load_default_config_resolves_paths() -> None:
    cfg = load_config()
    assert cfg.project_name == "ChurnMonk"
    assert cfg.project_root.exists()
    assert cfg.paths.raw_data_dir.is_absolute()
    assert cfg.paths.duckdb_path.name == "churnmonk.duckdb"
    assert cfg.modeling.prediction_horizon_days == 30
    assert 0.0 < cfg.economics.gross_margin <= 1.0


def test_env_overrides_llm_provider() -> None:
    env = EnvSettings(llm_provider="groq", churnmonk_env="test", log_level="DEBUG")
    cfg = load_config(env_settings=env)
    assert cfg.genai.provider == "groq"
    assert cfg.environment == "test"
    assert cfg.log_level == "DEBUG"


def test_invalid_economics_rejected() -> None:
    with pytest.raises(ValidationError):
        EconomicsConfig(gross_margin=1.5)

    with pytest.raises(ValidationError):
        EconomicsConfig(gross_margin=0.0)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml")


def test_setup_logging_writes_to_file(tmp_path: Path) -> None:
    log_path = tmp_path / "test.log"
    logger = setup_logging(level="INFO", log_file=log_path)
    logger.info("ChurnMonk logger operational")
    for handler in logger.handlers:
        handler.flush()
    assert log_path.exists()
    assert "ChurnMonk logger operational" in log_path.read_text(encoding="utf-8")
