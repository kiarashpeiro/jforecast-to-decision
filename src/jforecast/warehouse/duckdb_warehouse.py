"""DuckDB SQL warehouse over the canonical Parquet store.

DuckDB attaches to the Parquet directory zero-copy: the ``.duckdb`` file holds
only *views* plus any materialized aggregates, while the data itself stays in
compressed Parquet. Every downstream stage (forecasting, policies, reporting)
reads through these typed views — there is exactly one definition of the data.

Typical usage::

    with Warehouse.open(paths) as wh:
        df = wh.sql("SELECT * FROM v_store_day WHERE store_id = 'CA_1'").df()
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from jforecast.config import Paths


@dataclass(frozen=True)
class Warehouse:
    """SQL warehouse over the Parquet store.

    Views:
      - ``fact_sales``      unique_id × ds demand, joined to series metadata
      - ``dim_calendar``    calendar features (events, SNAP per state)
      - ``fact_prices``     weekly sell prices
      - ``v_calendar_features``  per-store day features (SNAP resolved to the store's state)
      - ``v_series_summary`` per-series demand profile incl. Syntetos–Boylan classification
      - ``v_store_day``     store-level daily demand (per-store WAPE grain)
    """

    con: duckdb.DuckDBPyConnection
    interim_dir: Path

    @classmethod
    def open(cls, paths: Paths, read_only: bool = True) -> Warehouse:
        interim = paths.interim
        if not (interim / "sales_long.parquet").exists():
            raise FileNotFoundError(
                f"No Parquet store at {interim}. Run `jforecast ingest` first."
            )
        paths.warehouse.parent.mkdir(parents=True, exist_ok=True)
        # The .duckdb file only holds views over Parquet; create it on first use
        # even when read_only was requested (views are re-registered below anyway).
        if read_only and not paths.warehouse.exists():
            con = duckdb.connect(str(paths.warehouse))
        else:
            con = duckdb.connect(str(paths.warehouse), read_only=read_only)
        wh = cls(con=con, interim_dir=interim)
        wh._create_views()
        return wh

    def __enter__(self) -> Warehouse:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.con.close()

    def sql(self, query: str) -> duckdb.DuckDBPyRelation:
        return self.con.sql(query)

    # ------------------------------------------------------------------ views

    def _create_views(self) -> None:
        p = self.interim_dir.as_posix()
        views: dict[str, str] = {
            "fact_sales": f"""
                SELECT s.unique_id, s.ds, s.y,
                       i.item_id, i.dept_id, i.cat_id, i.store_id, i.state_id
                FROM read_parquet('{p}/sales_long.parquet') s
                JOIN read_parquet('{p}/items.parquet') i USING (unique_id)
            """,
            "dim_calendar": f"""
                SELECT * FROM read_parquet('{p}/calendar.parquet')
            """,
            "fact_prices": f"""
                SELECT * FROM read_parquet('{p}/prices.parquet')
            """,
            "v_calendar_features": f"""
                SELECT c.date AS ds, i.state_id, c.wm_yr_wk, c.weekday, c.wday,
                       c.month, c.year,
                       c.event_name_1, c.event_type_1, c.event_name_2, c.event_type_2,
                       CASE i.state_id WHEN 'CA' THEN c.snap_CA
                                       WHEN 'TX' THEN c.snap_TX
                                       WHEN 'WI' THEN c.snap_WI END AS snap
                FROM read_parquet('{p}/calendar.parquet') c
                CROSS JOIN (SELECT DISTINCT state_id
                            FROM read_parquet('{p}/items.parquet')) i
            """,
            "v_store_day": f"""
                SELECT i.store_id, i.state_id, s.ds, SUM(s.y) AS units
                FROM read_parquet('{p}/sales_long.parquet') s
                JOIN read_parquet('{p}/items.parquet') i USING (unique_id)
                GROUP BY i.store_id, i.state_id, s.ds
            """,
            "v_series_summary": f"""
                WITH d AS (
                    SELECT unique_id, ds, y
                    FROM read_parquet('{p}/sales_long.parquet')
                ),
                stats AS (
                    SELECT unique_id,
                           COUNT(*)                    AS n_days,
                           SUM(y)                      AS total_units,
                           SUM(CASE WHEN y = 0 THEN 1 ELSE 0 END) AS zero_days,
                           AVG(y)                      AS mean_demand,
                           STDDEV(y)                   AS sd_demand,
                           AVG(CASE WHEN y > 0 THEN y END) AS mean_nonzero,
                           STDDEV(CASE WHEN y > 0 THEN y END) AS sd_nonzero,
                           COUNT(CASE WHEN y > 0 THEN 1 END)  AS n_nonzero
                    FROM d GROUP BY unique_id
                )
                SELECT unique_id, n_days, total_units, zero_days,
                       mean_demand, sd_demand, mean_nonzero, sd_nonzero, n_nonzero,
                       CASE WHEN n_nonzero > 0 THEN n_days::DOUBLE / n_nonzero END AS adi,
                       CASE WHEN n_nonzero > 1
                            THEN sd_nonzero * sd_nonzero / (mean_nonzero * mean_nonzero)
                       END AS cv2,
                       CASE
                           WHEN n_nonzero = 0                    THEN 'dead'
                           WHEN (n_days::DOUBLE / n_nonzero) < 1.32
                                AND (sd_nonzero * sd_nonzero
                                     / (mean_nonzero * mean_nonzero)) < 0.49 THEN 'smooth'
                           WHEN (n_days::DOUBLE / n_nonzero) < 1.32              THEN 'erratic'
                           WHEN (sd_nonzero * sd_nonzero
                                 / (mean_nonzero * mean_nonzero)) < 0.49         THEN 'intermittent'
                           ELSE 'lumpy'
                       END AS sb_class
                FROM stats
            """,
        }
        for name, body in views.items():
            self.con.execute(f"CREATE OR REPLACE VIEW {name} AS {body}")
