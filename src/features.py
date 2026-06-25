"""
Build the feature matrix from the merged energy+weather dataset.
All lag/rolling features use shift(24) to avoid data leakage.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/energy_weather.csv")

FEATURE_COLS = [
    # time
    "hour", "day_of_week", "month", "is_weekend",
    # weather (day-ahead forecast available in production)
    "shortwave_radiation", "temperature_2m", "wind_speed_10m",
    "wind_speed_100m", "cloud_cover", "wind_direction_10m", "precipitation",
    # lags
    "solar_lag_24h", "solar_lag_48h", "wind_lag_24h", "wind_lag_48h",
    # rolling
    "solar_rolling_3d", "solar_rolling_7d", "wind_rolling_3d", "wind_rolling_7d",
]


def build_features(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Returns (X, y_solar, y_wind) where:
      - X: feature matrix (hourly rows, no NaN)
      - y_solar: solar_mw target
      - y_wind: total_wind_mw target (onshore + offshore)
    """
    if df is None:
        df = pd.read_csv(DATA_PATH, index_col="timestamp_utc", parse_dates=True)

    df = df.copy()
    df["total_wind_mw"] = df["wind_onshore_mw"] + df["wind_offshore_mw"]

    # ── Time features ──────────────────────────────────────────────────────────
    df["hour"]        = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"]       = df.index.month
    df["is_weekend"]  = (df.index.dayofweek >= 5).astype(int)

    # ── Lag features (shift 24h to avoid leakage) ─────────────────────────────
    df["solar_lag_24h"]       = df["solar_mw"].shift(24)
    df["solar_lag_48h"]       = df["solar_mw"].shift(48)
    df["wind_lag_24h"]        = df["total_wind_mw"].shift(24)
    df["wind_lag_48h"]        = df["total_wind_mw"].shift(48)

    # ── Rolling means (anchored at -24h so no leakage) ────────────────────────
    base_solar = df["solar_mw"].shift(24)
    base_wind  = df["total_wind_mw"].shift(24)

    df["solar_rolling_3d"]  = base_solar.rolling(72).mean()
    df["solar_rolling_7d"]  = base_solar.rolling(168).mean()
    df["wind_rolling_3d"]   = base_wind.rolling(72).mean()
    df["wind_rolling_7d"]   = base_wind.rolling(168).mean()

    # ── Drop NaN rows (from lags/rolling requiring 7 days of history) ─────────
    df = df.dropna()

    X       = df[FEATURE_COLS]
    y_solar = df["solar_mw"]
    y_wind  = df["total_wind_mw"]

    return X, y_solar, y_wind


if __name__ == "__main__":
    X, y_solar, y_wind = build_features()
    print(f"X shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"\ny_solar  — mean: {y_solar.mean():.1f}  max: {y_solar.max():.1f}")
    print(f"y_wind   — mean: {y_wind.mean():.1f}  max: {y_wind.max():.1f}")
