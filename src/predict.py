"""
Generate next-day solar + wind forecasts using trained models.

Workflow:
  1. Load last 7+ days of actuals from CSV (needed for lag/rolling features)
  2. Fetch tomorrow's hourly weather from Open-Meteo forecast API (5 stations for wind)
  3. Append forecast weather rows, compute lag/rolling features
  4. Run solar and wind models on tomorrow's 24 rows
  5. Return point estimates + ±RMSE confidence bounds
"""

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from src.features import FEATURE_COLS
from src.extract_weather import WIND_STATIONS, WIND_VARS, _fetch_one, _average_wind

MODELS_DIR = Path("models")
DATA_PATH  = Path("data/processed/energy_weather.csv")

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
LAT, LON     = 51.1657, 10.4515

HOURLY_VARS = [
    "temperature_2m", "precipitation", "cloud_cover",
    "wind_speed_10m", "wind_speed_100m", "wind_direction_10m",
    "shortwave_radiation",
]


def _load_models():
    solar_model = joblib.load(MODELS_DIR / "solar_model.pkl")
    wind_model  = joblib.load(MODELS_DIR / "wind_model.pkl")
    return solar_model, wind_model


def _load_rmse() -> tuple[float, float]:
    try:
        solar_rmse = json.loads((MODELS_DIR / "solar_metrics.json").read_text())["rmse"]
        wind_rmse  = json.loads((MODELS_DIR / "wind_metrics.json").read_text())["rmse"]
    except (FileNotFoundError, KeyError):
        solar_rmse, wind_rmse = 882.2, 1480.1  # fallback to known values
    return solar_rmse, wind_rmse


def _fetch_forecast_weather() -> pd.DataFrame:
    """Fetch hourly weather for today + next 2 days; wind averaged across 5 stations."""
    fc_params = {"forecast_days": 3}

    base_df = _fetch_one(FORECAST_URL, LAT, LON, HOURLY_VARS, fc_params)

    wind_frames: dict[str, pd.DataFrame] = {}
    for name, (lat, lon) in WIND_STATIONS.items():
        wind_frames[name] = _fetch_one(FORECAST_URL, lat, lon, WIND_VARS, fc_params)

    return _average_wind(wind_frames, base_df)


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time + lag + rolling features. Mirrors features.py logic."""
    df = df.copy()
    df["hour"]        = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"]       = df.index.month
    df["is_weekend"]  = (df.index.dayofweek >= 5).astype(int)

    base_solar = df["solar_mw"].shift(24)
    base_wind  = df["total_wind_mw"].shift(24)

    df["solar_lag_24h"]    = df["solar_mw"].shift(24)
    df["solar_lag_48h"]    = df["solar_mw"].shift(48)
    df["wind_lag_24h"]     = df["total_wind_mw"].shift(24)
    df["wind_lag_48h"]     = df["total_wind_mw"].shift(48)
    df["solar_rolling_3d"] = base_solar.rolling(72).mean()
    df["solar_rolling_7d"] = base_solar.rolling(168).mean()
    df["wind_rolling_3d"]  = base_wind.rolling(72).mean()
    df["wind_rolling_7d"]  = base_wind.rolling(168).mean()
    return df


def predict_next_day() -> pd.DataFrame:
    """
    Returns a 24-row DataFrame indexed by tomorrow's UTC hours with columns:
      solar_mw_predicted, solar_mw_lower, solar_mw_upper,
      wind_mw_predicted,  wind_mw_lower,  wind_mw_upper
    """
    solar_model, wind_model = _load_models()
    solar_rmse, wind_rmse   = _load_rmse()

    hist = pd.read_csv(DATA_PATH, index_col="timestamp_utc", parse_dates=True)
    hist.index = pd.DatetimeIndex(hist.index).as_unit("ns")
    hist["total_wind_mw"] = hist["wind_onshore_mw"] + hist["wind_offshore_mw"]
    hist = hist.iloc[-8 * 24:]

    now_utc   = datetime.now(timezone.utc)
    tomorrow  = (now_utc + timedelta(days=1)).date()
    fc_weather = _fetch_forecast_weather()
    fc_weather = fc_weather.loc[fc_weather.index.date == tomorrow]

    if fc_weather.empty:
        raise RuntimeError(f"No forecast data for {tomorrow}")

    fc_weather["solar_mw"]        = np.nan
    fc_weather["wind_onshore_mw"]  = np.nan
    fc_weather["wind_offshore_mw"] = np.nan
    fc_weather["total_wind_mw"]    = np.nan

    shared_cols = [c for c in hist.columns if c in fc_weather.columns]
    combined    = pd.concat([hist[shared_cols], fc_weather[shared_cols]])
    combined    = combined[~combined.index.duplicated(keep="last")]
    combined    = _add_features(combined)

    tomorrow_rows = combined.loc[combined.index.date == tomorrow]
    X = tomorrow_rows[FEATURE_COLS]

    if X.isnull().any().any():
        missing = X.columns[X.isnull().any()].tolist()
        raise RuntimeError(f"NaN in prediction features: {missing}. Need more history.")

    solar_pred = np.clip(solar_model.predict(X), 0, None)
    wind_pred  = np.clip(wind_model.predict(X), 0, None)

    return pd.DataFrame({
        "solar_mw_predicted": solar_pred.round(1),
        "solar_mw_lower":     np.clip(solar_pred - solar_rmse, 0, None).round(1),
        "solar_mw_upper":     (solar_pred + solar_rmse).round(1),
        "wind_mw_predicted":  wind_pred.round(1),
        "wind_mw_lower":      np.clip(wind_pred - wind_rmse, 0, None).round(1),
        "wind_mw_upper":      (wind_pred + wind_rmse).round(1),
    }, index=tomorrow_rows.index)


def predict_historical(days: int = 7) -> pd.DataFrame:
    """
    Run models on the last `days` days of known weather.
    Returns actual vs predicted for solar and wind.
    """
    solar_model, wind_model = _load_models()

    df = pd.read_csv(DATA_PATH, index_col="timestamp_utc", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    df["total_wind_mw"] = df["wind_onshore_mw"] + df["wind_offshore_mw"]

    df = _add_features(df)
    df = df.dropna(subset=FEATURE_COLS)

    cutoff = df.index.max() - pd.Timedelta(days=days)
    df = df[df.index > cutoff]

    X = df[FEATURE_COLS]
    solar_pred = np.clip(solar_model.predict(X), 0, None)
    wind_pred  = np.clip(wind_model.predict(X), 0, None)

    return pd.DataFrame({
        "solar_mw_actual":    df["solar_mw"].round(1),
        "solar_mw_predicted": solar_pred.round(1),
        "wind_mw_actual":     df["total_wind_mw"].round(1),
        "wind_mw_predicted":  wind_pred.round(1),
    }, index=df.index)


if __name__ == "__main__":
    print("Next-day forecast:")
    fc = predict_next_day()
    print(fc.to_string())
    print(f"\nTotal solar tomorrow: {fc['solar_mw_predicted'].sum():.0f} MWh")
    print(f"Total wind tomorrow:  {fc['wind_mw_predicted'].sum():.0f} MWh")
