"""
PostgreSQL persistence — optional. All writes are no-ops when DATABASE_URL is unset.
"""

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")


def _get_conn():
    import psycopg2
    return psycopg2.connect(DATABASE_URL)


def write_forecasts(df: pd.DataFrame, forecast_date: str, model_version: str = "1.0") -> None:
    """Persist a 24-row forecast DataFrame to the forecasts table."""
    if not DATABASE_URL:
        return
    try:
        conn = _get_conn()
        cur = conn.cursor()
        for ts, row in df.iterrows():
            cur.execute(
                """
                INSERT INTO forecasts (forecast_date, timestamp_utc, solar_mw, wind_mw, model_version)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (forecast_date, timestamp_utc) DO UPDATE
                    SET solar_mw       = EXCLUDED.solar_mw,
                        wind_mw        = EXCLUDED.wind_mw,
                        model_version  = EXCLUDED.model_version
                """,
                (
                    forecast_date,
                    ts.isoformat(),
                    float(row["solar_mw_predicted"]),
                    float(row["wind_mw_predicted"]),
                    model_version,
                ),
            )
        conn.commit()
        cur.close()
        conn.close()
        logger.info("Persisted %d forecast rows to DB", len(df))
    except Exception as exc:
        logger.warning("DB write failed (forecasts): %s", exc)


def write_actuals(df: pd.DataFrame) -> None:
    """Persist actuals DataFrame (solar_mw, wind_onshore_mw, wind_offshore_mw) to actuals table."""
    if not DATABASE_URL:
        return
    try:
        conn = _get_conn()
        cur = conn.cursor()
        for ts, row in df.iterrows():
            cur.execute(
                """
                INSERT INTO actuals (timestamp_utc, solar_mw, wind_onshore_mw, wind_offshore_mw)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (timestamp_utc) DO NOTHING
                """,
                (
                    ts.isoformat(),
                    float(row["solar_mw"])          if pd.notna(row.get("solar_mw"))          else None,
                    float(row["wind_onshore_mw"])   if pd.notna(row.get("wind_onshore_mw"))   else None,
                    float(row["wind_offshore_mw"])  if pd.notna(row.get("wind_offshore_mw"))  else None,
                ),
            )
        conn.commit()
        cur.close()
        conn.close()
        logger.info("Persisted %d actual rows to DB", len(df))
    except Exception as exc:
        logger.warning("DB write failed (actuals): %s", exc)
