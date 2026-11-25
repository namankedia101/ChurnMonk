"""Centralized, typed configuration loader for ChurnMonk.

Combines YAML configuration (configs/base.yaml) with environment variables (.env),
resolving all file paths relative to the project root so the codebase stays portable
across Windows, Linux, and Docker containers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# ChurnMonk/src/churnmonk/config.py -> parents[2] is ChurnMonk/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


class PathsConfig(BaseModel):
    """Filesystem locations resolved relative to project_root."""

    raw_data_dir: Path
    processed_data_dir: Path
    synthetic_data_dir: Path
    external_data_dir: Path
    artifacts_dir: Path
    knowledge_base_dir: Path
    duckdb_path: Path

    def resolve_all(self, root: Path) -> "PathsConfig":
        """Convert relative paths to absolute paths anchored at root."""
        resolved: dict[str, Path] = {}
        for field_name, path_val in self:
            resolved[field_name] = path_val if path_val.is_absolute() else (root / path_val)
        return PathsConfig(**resolved)


class ComputeConfig(BaseModel):
    """Local resource limits and reproducibility settings."""

    duckdb_memory_limit: str = Field(default="4GB")
    duckdb_threads: int = Field(default=4, ge=1)
    random_seed: int = Field(default=42, ge=0)


class ModelingConfig(BaseModel):
    """Core churn modeling configuration."""

    prediction_horizon_days: int = Field(default=30, ge=1, le=365)
    dev_sample_subscribers: int = Field(default=100_000, ge=1_000)


class EconomicsConfig(BaseModel):
    """Unit economics and CLV parameters."""

    currency: str = Field(default="NTD", min_length=1)
    gross_margin: float = Field(default=0.30, gt=0.0, le=1.0)
    clv_horizon_months: int = Field(default=12, ge=1, le=120)
    monthly_discount_rate: float = Field(default=0.01, ge=0.0, lt=1.0)


class GenAIConfig(BaseModel):
    """Provider-agnostic LLM configuration."""

    provider: Literal["gemini", "openai", "groq", "ollama", "mock"] = "gemini"
    model_name: str = "gemini-2.5-flash"
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)


class EnvSettings(BaseSettings):
    """Environment-level settings and secrets loaded from .env or OS env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    churnmonk_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    llm_provider: Literal["gemini", "openai", "groq", "ollama", "mock"] | None = None
    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    mlflow_tracking_uri: str | None = None
    database_url: str | None = None


class AppConfig(BaseModel):
    """Root application configuration."""

    project_name: str
    environment: Literal["dev", "test", "prod"]
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    project_root: Path
    paths: PathsConfig
    compute: ComputeConfig
    modeling: ModelingConfig
    economics: EconomicsConfig
    genai: GenAIConfig
    env: EnvSettings


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
    env_settings: EnvSettings | None = None,
) -> AppConfig:
    """Load and validate ChurnMonk configuration from YAML + environment."""
    root = (project_root or PROJECT_ROOT).resolve()
    cfg_path = config_path or (root / "configs" / "base.yaml")
    raw = _read_yaml(cfg_path)
    env = env_settings or EnvSettings()

    genai_dict = dict(raw.get("genai", {}))
    if env.llm_provider is not None:
        genai_dict["provider"] = env.llm_provider

    paths = PathsConfig(**raw["paths"]).resolve_all(root)

    return AppConfig(
        project_name=raw.get("project_name", "ChurnMonk"),
        environment=env.churnmonk_env,
        log_level=env.log_level,
        project_root=root,
        paths=paths,
        compute=ComputeConfig(**raw.get("compute", {})),
        modeling=ModelingConfig(**raw.get("modeling", {})),
        economics=EconomicsConfig(**raw.get("economics", {})),
        genai=GenAIConfig(**genai_dict),
        env=env,
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached singleton accessor for runtime application configuration."""
    return load_config()
