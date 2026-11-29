"""Central configuration for the JForecast pipeline.

All pipeline stages read paths and constants from here so that a single override
(environment variable or explicit argument) re-targets the whole pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_ENV_ROOT = "JFORECAST_ROOT"


def _default_root() -> Path:
    """Resolve the project root.

    Priority: ``JFORECAST_ROOT`` env var → the repository root inferred from this
    file's location (``<root>/src/jforecast/config.py`` → ``<root>``) → cwd.
    """
    env_root = os.environ.get(_ENV_ROOT)
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    if here.parent.name == "jforecast" and here.parents[1].name == "src":
        return here.parents[1].parent
    return Path.cwd()


@dataclass(frozen=True)
class Paths:
    """Canonical locations for every artifact the pipeline reads or writes.

    ``raw`` holds the M5 CSVs exactly as downloaded from Kaggle; ``interim`` holds
    the normalized long-format Parquet store; ``processed`` holds the exports the
    dashboard seeds from. M5 data is never committed to git (see .gitignore).
    """

    root: Path
    raw: Path
    interim: Path
    processed: Path
    warehouse: Path  # path to the DuckDB database file

    @classmethod
    def from_root(cls, root: Path | None = None) -> Paths:
        root = (root or _default_root()).resolve()
        data = root / "data"
        return cls(
            root=root,
            raw=data / "raw",
            interim=data / "interim",
            processed=data / "processed",
            warehouse=data / "warehouse.duckdb",
        )

    def ensure_dirs(self) -> Paths:
        for d in (self.raw, self.interim, self.processed):
            d.mkdir(parents=True, exist_ok=True)
        self.warehouse.parent.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline-wide constants.

    ``horizon`` is the official M5 evaluation horizon (28 days); ``validation_days``
    is the tail of the training window reserved for the h=28 cross-validation
    scored against the official M5 benchmarks.
    """

    horizon: int = 28
    validation_days: int = 28
    freq: str = "D"
    random_seed: int = 42

    # --- simulation / policy economics (per-unit defaults; overridden per run) ---
    holding_cost_per_unit_day: float = 0.02
    stockout_cost_per_unit: float = 1.00
    ordering_cost_fixed: float = 0.50
    lead_time_days: int = 3
    lead_time_stochastic: bool = True

    paths: Paths = field(default_factory=Paths.from_root)


def default_config(root: Path | None = None) -> PipelineConfig:
    """Build a :class:`PipelineConfig` rooted at ``root`` (or the auto-detected root)."""
    return PipelineConfig(paths=Paths.from_root(root))
