"""
FastAPI service for renewable energy forecasts.

Endpoints:
  GET /           — dashboard (HTML)
  GET /health     — liveness check
  GET /metrics    — model performance (MAE, RMSE, R²)
  GET /forecast   — next-day hourly solar + wind predictions with CI bounds
  GET /historical — last N days actual vs predicted
"""

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from src.predict import predict_next_day, predict_historical
from src.scheduler import create_scheduler
from src import db

logger = logging.getLogger(__name__)
MODELS_DIR = Path("models")


@asynccontextmanager
async def lifespan(app):
    scheduler = create_scheduler()
    scheduler.start()
    logger.info("Scheduler started — daily refresh at 02:00 UTC")
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(
    title="Renewable Energy Forecast API",
    description="Next-day solar and wind generation forecast for Germany",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/metrics")
def metrics():
    """Model performance metrics (MAE, RMSE, R²) for solar and wind models."""
    result = {}
    for target in ("solar", "wind"):
        path = MODELS_DIR / f"{target}_metrics.json"
        try:
            result[target] = json.loads(path.read_text())
        except FileNotFoundError:
            result[target] = {}
    return result


@app.get("/forecast")
def forecast():
    """Next-day hourly solar + wind generation forecast (MW) with ±RMSE confidence bounds."""
    try:
        df = predict_next_day()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    forecast_date = df.index[0].date().isoformat()

    records = []
    for ts, row in df.iterrows():
        records.append({
            "timestamp_utc":      ts.isoformat(),
            "solar_mw_predicted": row["solar_mw_predicted"],
            "solar_mw_lower":     row["solar_mw_lower"],
            "solar_mw_upper":     row["solar_mw_upper"],
            "wind_mw_predicted":  row["wind_mw_predicted"],
            "wind_mw_lower":      row["wind_mw_lower"],
            "wind_mw_upper":      row["wind_mw_upper"],
        })

    db.write_forecasts(df, forecast_date)

    return JSONResponse({
        "forecast_date": forecast_date,
        "generated_at":  datetime.now(timezone.utc).isoformat(),
        "hours":         records,
        "daily_totals": {
            "solar_mwh": round(float(df["solar_mw_predicted"].sum()), 1),
            "wind_mwh":  round(float(df["wind_mw_predicted"].sum()), 1),
        },
    })


@app.get("/historical")
def historical(days: int = 7):
    """Last N days of actual vs predicted generation (1 ≤ days ≤ 30)."""
    if not 1 <= days <= 30:
        raise HTTPException(status_code=400, detail="days must be between 1 and 30")

    try:
        df = predict_historical(days=days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    records = []
    for ts, row in df.iterrows():
        records.append({
            "timestamp_utc":      ts.isoformat(),
            "solar_mw_actual":    row["solar_mw_actual"],
            "solar_mw_predicted": row["solar_mw_predicted"],
            "wind_mw_actual":     row["wind_mw_actual"],
            "wind_mw_predicted":  row["wind_mw_predicted"],
        })

    return JSONResponse({
        "days":         days,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hours":        records,
    })
