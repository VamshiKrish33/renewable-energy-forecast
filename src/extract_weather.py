"""
Fetch historical hourly weather from Open-Meteo archive API.
Wind variables (speed, direction) are averaged across 5 German stations
to better capture the country-wide wind generation pattern.
Non-wind variables come from a single central station.
No API key required.
"""

from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
RAW_DIR = Path("data/raw")

# Used for temperature, radiation, cloud cover, precipitation
CENTRAL = (51.1657, 10.4515)

# 5 stations spanning Germany's wind generation geography
WIND_STATIONS = {
    "north":   (54.32, 10.13),  # Kiel — North Sea coast (offshore wind)
    "baltic":  (54.09, 12.14),  # Rostock — Baltic coast (offshore wind)
    "central": (51.17, 10.45),  # Central Germany
    "west":    (51.22,  6.77),  # Düsseldorf — Rhineland
    "east":    (51.34, 12.38),  # Leipzig — East Germany
}

WIND_VARS = ["wind_speed_10m", "wind_speed_100m", "wind_direction_10m"]

HOURLY_VARS = [
    "temperature_2m", "precipitation", "cloud_cover",
    "wind_speed_10m", "wind_speed_100m", "wind_direction_10m",
    "shortwave_radiation",
]


def _fetch_one(url: str, lat: float, lon: float, variables: list[str], extra: dict) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ",".join(variables),
        "timezone": "UTC",
        **extra,
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"]).set_index("timestamp_utc")


def _circular_mean_deg(matrix: np.ndarray) -> np.ndarray:
    """Row-wise circular mean of wind directions (degrees)."""
    rad = np.deg2rad(matrix)
    return (np.rad2deg(np.arctan2(np.sin(rad).mean(axis=1), np.cos(rad).mean(axis=1))) % 360)


def _average_wind(frames: dict[str, pd.DataFrame], base: pd.DataFrame) -> pd.DataFrame:
    """Replace base wind columns with station-averaged values."""
    speed_10  = np.column_stack([frames[n]["wind_speed_10m"].values  for n in WIND_STATIONS])
    speed_100 = np.column_stack([frames[n]["wind_speed_100m"].values for n in WIND_STATIONS])
    dir_10    = np.column_stack([frames[n]["wind_direction_10m"].values for n in WIND_STATIONS])

    base = base.copy()
    base["wind_speed_10m"]    = speed_10.mean(axis=1)
    base["wind_speed_100m"]   = speed_100.mean(axis=1)
    base["wind_direction_10m"] = _circular_mean_deg(dir_10)
    return base


def fetch_weather(days: int = 90) -> pd.DataFrame:
    """
    Fetch last `days` of hourly weather.
    Wind features are averaged across 5 German stations.
    Returns DataFrame indexed by UTC timestamp with same columns as before.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    end   = datetime.now(timezone.utc).date()
    start = end - timedelta(days=days)
    date_params = {"start_date": start.isoformat(), "end_date": end.isoformat()}

    print(f"  Fetching weather (central) {start} → {end}...")
    base_df = _fetch_one(ARCHIVE_URL, CENTRAL[0], CENTRAL[1], HOURLY_VARS, date_params)

    wind_frames: dict[str, pd.DataFrame] = {}
    for name, (lat, lon) in WIND_STATIONS.items():
        print(f"  Fetching wind ({name}) {lat:.2f}°N {lon:.2f}°E...")
        wind_frames[name] = _fetch_one(ARCHIVE_URL, lat, lon, WIND_VARS, date_params)

    base_df = _average_wind(wind_frames, base_df)

    raw_path = RAW_DIR / "weather_historical.json"
    raw_path.write_text('{"note": "multi-station wind average — see WIND_STATIONS in extract_weather.py"}')
    print(f"  Multi-station weather merged  ({len(base_df)} rows)")

    return base_df


if __name__ == "__main__":
    df = fetch_weather(days=90)
    print(df.tail())
    print(f"\nShape: {df.shape}")
