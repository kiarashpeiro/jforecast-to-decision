"""Scaffold sanity: package imports, version, and path resolution."""

import jforecast
from jforecast.config import Paths, default_config


def test_version() -> None:
    assert jforecast.__version__ == "0.1.0"


def test_default_paths_layout(tmp_path) -> None:
    # Use a real (pytest-provided) temp dir: Path.resolve() is drive-aware on Windows.
    paths = Paths.from_root(tmp_path)
    assert paths.raw == tmp_path / "data" / "raw"
    assert paths.interim == tmp_path / "data" / "interim"
    assert paths.processed == tmp_path / "data" / "processed"
    assert paths.warehouse == tmp_path / "data" / "warehouse.duckdb"


def test_ensure_dirs(tmp_path) -> None:
    paths = Paths.from_root(tmp_path).ensure_dirs()
    for d in (paths.raw, paths.interim, paths.processed):
        assert d.is_dir()


def test_config_defaults() -> None:
    cfg = default_config()
    # Official M5 evaluation horizon.
    assert cfg.horizon == 28
    assert cfg.validation_days == 28
    assert cfg.freq == "D"
    # Paths point inside the project root.
    assert cfg.paths.interim.parent == cfg.paths.raw.parent
