"""
Orchestrate Step 1: extract → transform → save.
Run: python -m src.pipeline
"""

from src.extract_smard import fetch_smard
from src.extract_weather import fetch_weather
from src.transform import merge_and_save
from src import db


def run_step1(days: int = 90) -> None:
    print("=== Step 1: Data Collection ===")
    print("\n[1/3] Fetching SMARD generation data...")
    smard = fetch_smard(days=days)
    print(f"      SMARD shape: {smard.shape}")

    print("\n[2/3] Fetching Open-Meteo weather data...")
    weather = fetch_weather(days=days)
    print(f"      Weather shape: {weather.shape}")

    print("\n[3/3] Merging and saving...")
    merged = merge_and_save(smard, weather)

    db.write_actuals(merged)

    print("\n=== Step 1 Complete ===")
    print(merged.describe().to_string())


if __name__ == "__main__":
    run_step1()
