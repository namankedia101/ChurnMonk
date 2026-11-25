"""Managed DuckDB connection factory for out-of-core local execution."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from churnmonk.config import AppConfig, get_config


def create_connection(
    db_path: Path | str = ":memory:",
    config: AppConfig | None = None,
    read_only: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection constrained by project compute settings."""
    cfg = config or get_config()
    target = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path))

    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(database=target, read_only=read_only)

    if not read_only:
        temp_dir = cfg.paths.artifacts_dir / "duckdb_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        conn.execute(f"SET memory_limit = '{cfg.compute.duckdb_memory_limit}'")
        conn.execute(f"SET threads = {cfg.compute.duckdb_threads}")
        conn.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")

    return conn


@contextmanager
def duckdb_session(
    db_path: Path | str = ":memory:",
    config: AppConfig | None = None,
    read_only: bool = False,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Context manager ensuring DuckDB connections are cleanly closed."""
    conn = create_connection(db_path=db_path, config=config, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()
