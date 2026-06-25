"""
Fetch German electricity generation data from the SMARD API.

SMARD serves data in chunks. Workflow:
  1. GET index_{resolution}.json  → list of chunk timestamps
  2. For each relevant chunk: GET {filter}_{region}_{resolution}_{ts}.json
  3. Concatenate, resample to hourly, return DataFrame.
"""

import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.smard.de/app/chart_data"
REGION = "DE"
RESOLUTION = "quarterhour"

# SMARD filter IDs verified empirically (4068=solar 0@night, 4067=wind_onshore, 1225=wind_offshore)
FILTERS = {
    "solar": 4068,
    "wind_onshore": 4067,
    "wind_offshore": 1225,
}

RAW_DIR = Path("data/raw")


def _fetch_index(filter_id: int) -> list[int]:
    """Return list of chunk timestamps available for this filter."""
    url = f"{BASE_URL}/{filter_id}/{REGION}/index_{RESOLUTION}.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()["timestamps"]


def _fetch_chunk(filter_id: int, timestamp: int) -> pd.DataFrame:
    """Fetch one data chunk and return as DataFrame with UTC index."""
    url = f"{BASE_URL}/{filter_id}/{REGION}/{filter_id}_{REGION}_{RESOLUTION}_{timestamp}.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    series = resp.json()["series"]
    if not series:
        return pd.DataFrame(columns=["timestamp_utc", "value_mw"])
    df = pd.DataFrame(series, columns=["timestamp_ms", "value_mw"])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df[["timestamp_utc", "value_mw"]]


def fetch_smard(days: int = 90) -> pd.DataFrame:
    """
    Fetch the last `days` of generation data for solar, wind_onshore, wind_offshore.
    Returns hourly DataFrame indexed by UTC timestamp.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cutoff_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

    all_series = {}
    for name, filter_id in FILTERS.items():
        print(f"  Fetching SMARD index for {name} (filter {filter_id})...")
        timestamps = _fetch_index(filter_id)
        # Keep only chunks that may contain data within our window
        relevant = [ts for ts in timestamps if ts >= cutoff_ms - 7 * 24 * 3600 * 1000]

        chunks = []
        for ts in relevant:
            try:
                df = _fetch_chunk(filter_id, ts)
                chunks.append(df)
                time.sleep(0.2)  # be polite to the API
            except Exception as e:
                print(f"    Warning: chunk {ts} failed: {e}")

        if not chunks:
            print(f"    No data for {name}")
            continue

        combined = pd.concat(chunks, ignore_index=True)
        combined = combined[combined["timestamp_utc"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
        combined = combined.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")

        # Resample 15-min → hourly mean (MW average over the hour)
        combined = combined.set_index("timestamp_utc")
        hourly = combined["value_mw"].resample("h").mean().rename(f"{name}_mw")
        all_series[f"{name}_mw"] = hourly

        # Save raw chunk as JSON
        raw_path = RAW_DIR / f"smard_{name}.json"
        combined.reset_index().to_json(raw_path, orient="records", date_format="iso")
        print(f"    Saved {len(combined)} 15-min rows → {raw_path}")

    result = pd.DataFrame(all_series)
    result.index.name = "timestamp_utc"
    return result


if __name__ == "__main__":
    df = fetch_smard(days=90)
    print(df.tail())
    print(f"\nShape: {df.shape}")
