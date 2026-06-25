"""
Merge SMARD generation data with Open-Meteo weather data.
Output: data/processed/energy_weather.csv, one row per UTC hour.
"""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")


def merge_and_save(smard_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-join on hourly UTC timestamp, drop rows where generation is all-null,
    save to CSV, return merged DataFrame.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Normalize both indexes to datetime64[ns, UTC] so the join matches
    smard_df.index = pd.DatetimeIndex(smard_df.index).as_unit("ns")
    weather_df.index = pd.DatetimeIndex(weather_df.index).as_unit("ns")
    merged = smard_df.join(weather_df, how="inner")

    # Drop hours with no generation data at all
    gen_cols = [c for c in merged.columns if c.endswith("_mw")]
    if gen_cols:
        merged = merged.dropna(subset=gen_cols, how="all")

    out_path = PROCESSED_DIR / "energy_weather.csv"
    merged.to_csv(out_path)
    print(f"Saved merged dataset → {out_path}  ({len(merged)} rows, {len(merged.columns)} cols)")
    return merged


if __name__ == "__main__":
    from src.extract_smard import fetch_smard
    from src.extract_weather import fetch_weather

    smard = fetch_smard(days=90)
    weather = fetch_weather(days=90)
    df = merge_and_save(smard, weather)
    print(df.tail())
