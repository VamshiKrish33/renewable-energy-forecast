"""
Train and compare 4 models for solar and wind generation forecasting.
Time-series split: last 14 days = test set.
Saves best model per target to models/.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.features import build_features

MODELS_DIR = Path("models")
TEST_DAYS = 14


def _make_models() -> dict:
    return {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=4,
            n_jobs=-1, random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbose=-1,
        ),
    }


def _evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, None)  # generation can't be negative
    return {
        "MAE":  mean_absolute_error(y_test, preds),
        "RMSE": mean_squared_error(y_test, preds) ** 0.5,
        "R2":   r2_score(y_test, preds),
    }


def train_target(
    X_train: pd.DataFrame, X_test: pd.DataFrame,
    y_train: pd.Series, y_test: pd.Series,
    target_name: str,
) -> tuple[str, object, dict]:
    """Train all models for one target. Returns (best_name, best_model, all_metrics)."""
    MODELS_DIR.mkdir(exist_ok=True)

    all_metrics = {}
    best_name, best_model, best_mae = None, None, float("inf")

    for name, model in _make_models().items():
        model.fit(X_train, y_train)
        metrics = _evaluate(model, X_test, y_test)
        all_metrics[name] = metrics

        print(f"  {name:20s}  MAE={metrics['MAE']:7.1f}  RMSE={metrics['RMSE']:7.1f}  R²={metrics['R2']:.4f}")

        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            best_name = name
            best_model = model

    save_path = MODELS_DIR / f"{target_name}_model.pkl"
    joblib.dump(best_model, save_path)

    best_metrics = all_metrics[best_name]
    metrics_path = MODELS_DIR / f"{target_name}_metrics.json"
    metrics_path.write_text(
        __import__("json").dumps({
            "model":     best_name,
            "mae":       round(best_metrics["MAE"],  1),
            "rmse":      round(best_metrics["RMSE"], 1),
            "r2":        round(best_metrics["R2"],   4),
            "test_days": TEST_DAYS,
        }, indent=2)
    )
    print(f"\n  Best: {best_name}  →  saved to {save_path}")
    return best_name, best_model, all_metrics


def train_all() -> None:
    print("=== Step 3: Feature Engineering + Model Training ===\n")

    print("[1/2] Building features...")
    X, y_solar, y_wind = build_features()
    print(f"      Dataset: {X.shape[0]} rows × {X.shape[1]} features")

    # Time-series split — last TEST_DAYS days as held-out test
    split_idx = X.shape[0] - TEST_DAYS * 24
    X_train, X_test     = X.iloc[:split_idx],     X.iloc[split_idx:]
    ys_train, ys_test   = y_solar.iloc[:split_idx], y_solar.iloc[split_idx:]
    yw_train, yw_test   = y_wind.iloc[:split_idx],  y_wind.iloc[split_idx:]

    print(f"      Train: {len(X_train)} rows  |  Test: {len(X_test)} rows ({TEST_DAYS} days)\n")

    print("[2a] Training SOLAR models:")
    train_target(X_train, X_test, ys_train, ys_test, "solar")

    print("\n[2b] Training WIND models:")
    train_target(X_train, X_test, yw_train, yw_test, "wind")

    print("\n=== Training Complete ===")


if __name__ == "__main__":
    train_all()
