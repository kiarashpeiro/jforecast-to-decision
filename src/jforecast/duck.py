"""DuckDB connection factory with project-wide resource caps.

Every DuckDB connection in the project is created here so the resource
policy lives in one place. The defaults are sized for the smallest machine
this project is developed on (6 GB RAM, 4 cores): a hard memory limit keeps
DuckDB from competing with the Python process, and a temp directory lets
oversized intermediates spill to disk instead of failing.
"""

from __future__ import annotations

import duckdb

from jforecast.config import Paths

DUCKDB_MEMORY_LIMIT = "1GB"
DUCKDB_THREADS = 2


def connect(paths: Paths | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection; spills to ``data/.duckdb_tmp`` if ``paths`` is given."""
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET threads = {DUCKDB_THREADS}")
    if paths is not None:
        tmp = paths.root / "data" / ".duckdb_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    return con
