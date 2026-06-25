# Renewable Energy Forecast

Next-day solar and wind power generation forecasting for Germany, built on real grid data (SMARD) and weather forecasts (Open-Meteo). A complete ML pipeline from raw API data to a live REST API.

---

## Architecture

```
┌──────────────────┐     ┌──────────────────────┐
│   SMARD API       │     │   Open-Meteo API      │
│  smard.de/app/   │     │  open-meteo.com       │
│  chart_data      │     │  (archive + forecast) │
│  solar, wind     │     │  7 weather variables  │
└────────┬─────────┘     └──────────┬────────────┘
         │  15-min MW                │  hourly
         ▼                           ▼
┌─────────────────────────────────────────────────┐
│                src/pipeline.py                   │
│  extract_smard.py   +   extract_weather.py       │
│         resample to hourly  →  transform.py      │
│         inner join on UTC timestamp              │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
           data/processed/energy_weather.csv
           (2 160 rows × 10 cols, 90 days)
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│           src/features.py + src/train.py         │
│  time features · 24h/48h lags · 3d/7d rolling   │
│  19 features · 14-day held-out test split        │
│                                                  │
│  solar  → LightGBM  (R² = 0.96)                 │
│  wind   → LinearRegression (R² = 0.64)          │
│                                                  │
│  models/solar_model.pkl                          │
│  models/wind_model.pkl                           │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│              FastAPI  src/api.py                 │
│                                                  │
│  GET /health       liveness check                │
│  GET /forecast     next-day 24h predictions      │
│  GET /historical   past N days actual vs pred    │
└─────────────────────────────────────────────────┘
```

---

## Data Sources

| Source | What | Resolution | API Key |
|--------|------|-----------|---------|
| [SMARD](https://www.smard.de/en) | German electricity generation (solar, wind onshore, wind offshore) | 15-min → resampled hourly | None |
| [Open-Meteo Archive](https://open-meteo.com/en/docs/historical-weather-api) | Historical weather at central Germany (51.17°N, 10.45°E) | Hourly | None |
| [Open-Meteo Forecast](https://open-meteo.com/en/docs) | Day-ahead weather forecast for predictions | Hourly | None |

**Weather variables used:** `shortwave_radiation`, `temperature_2m`, `wind_speed_10m`, `wind_speed_100m`, `wind_direction_10m`, `cloud_cover`, `precipitation`

---

## EDA Highlights

90 days of data (March–June 2026), 2 160 hourly rows.

**Solar generation vs shortwave radiation — r = 0.91**

Solar follows a clear bell curve (0 MW at night, ~13 000 MW at solar noon in June). Radiation is the dominant predictor.

![Solar EDA](data/processed/eda_solar.png)

**Wind generation vs wind speed at 100m — r = 0.72**

Wind generation correlates more strongly with hub-height wind speed (100m) than surface wind (10m), which is expected since modern turbines operate at 80–150m.

![Wind EDA](data/processed/eda_wind.png)

**Daily patterns**

Solar peaks at 11:00–13:00 UTC. Wind shows no strong diurnal pattern, with slight increases overnight.

![Patterns EDA](data/processed/eda_patterns.png)

**Correlation matrix**

`shortwave_radiation → solar` and `wind_speed_100m → wind` are the strongest physical links. Solar and wind are mildly anti-correlated (−0.29) — complementary sources.

![Correlation](data/processed/eda_correlation.png)

---

## Model Results

14-day held-out test set (time-series split, no shuffle).

### Solar Generation

| Model | MAE (MW) | RMSE (MW) | R² |
|-------|---------|----------|-----|
| **LightGBM** ✓ | **528** | **882** | **0.9585** |
| Random Forest | 529 | 891 | 0.9577 |
| XGBoost | 545 | 921 | 0.9548 |
| Linear Regression | 649 | 1 010 | 0.9456 |

### Wind Generation (onshore + offshore)

| Model | MAE (MW) | RMSE (MW) | R² |
|-------|---------|----------|-----|
| **Linear Regression** ✓ | **1 189** | **1 480** | **0.6359** |
| Random Forest | 1 412 | 1 740 | 0.4969 |
| XGBoost | 1 469 | 1 813 | 0.4539 |
| LightGBM | 1 501 | 1 859 | 0.4253 |

**Why solar outperforms wind:** Radiation has a near-linear relationship with solar output and is measured at the generation site. Wind generation spans all of Germany, but the model uses weather at a single central point — spatial mismatch limits accuracy. Linear Regression beats tree models on wind because the relationship is approximately linear in this dataset and tree models overfit the 14-day test window.

---

## Project Structure

```
renewable-energy-forecast/
├── src/
│   ├── extract_smard.py    fetch SMARD grid data (solar, wind)
│   ├── extract_weather.py  fetch Open-Meteo weather
│   ├── transform.py        merge on UTC timestamp
│   ├── features.py         time/lag/rolling feature engineering
│   ├── train.py            train & compare 4 models, save best
│   ├── predict.py          next-day forecast + historical comparison
│   ├── api.py              FastAPI REST API
│   └── pipeline.py         orchestrate full ETL
├── notebooks/
│   └── eda.ipynb           exploratory data analysis
├── models/
│   ├── solar_model.pkl     LightGBM (R² = 0.96)
│   └── wind_model.pkl      LinearRegression (R² = 0.64)
├── data/
│   ├── raw/                SMARD + weather JSON responses
│   └── processed/          energy_weather.csv + EDA charts
├── sql/
│   └── create_tables.sql   PostgreSQL schema
├── dags/
│   └── energy_forecast_dag.py  Airflow DAG (optional)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Setup

### Local

```bash
git clone <repo>
cd renewable-energy-forecast

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Step 1 — fetch data and build dataset
python -m src.pipeline

# Step 2 — explore (optional)
jupyter notebook notebooks/eda.ipynb

# Step 3 — train models
python -m src.train

# Step 4 — start API
uvicorn src.api:app --reload
```

### Docker

```bash
# Build and start API + PostgreSQL
docker-compose up --build

# API available at http://localhost:8000
# PostgreSQL at localhost:5432 (user: forecast, db: energy)
```

> **Note:** Run `python -m src.pipeline` and `python -m src.train` locally first to generate `data/processed/energy_weather.csv` and `models/*.pkl` before building the Docker image. The `data/` directory is mounted as a volume; models are baked into the image.

---

## API Reference

Base URL: `http://localhost:8000`

### `GET /health`

```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "timestamp": "2026-06-25T08:00:00+00:00"}
```

---

### `GET /forecast`

Next-day hourly solar + wind generation forecast.

```bash
curl http://localhost:8000/forecast
```
```json
{
  "forecast_date": "2026-06-25",
  "generated_at": "2026-06-24T21:15:49+00:00",
  "hours": [
    {
      "timestamp_utc": "2026-06-25T00:00:00+00:00",
      "solar_mw_predicted": 194.0,
      "wind_mw_predicted": 912.3
    },
    {
      "timestamp_utc": "2026-06-25T12:00:00+00:00",
      "solar_mw_predicted": 13036.0,
      "wind_mw_predicted": 0.0
    }
  ],
  "daily_totals": {
    "solar_mwh": 123493.2,
    "wind_mwh": 18233.5
  }
}
```

---

### `GET /historical?days=7`

Last N days of actual vs predicted (1 ≤ days ≤ 30).

```bash
curl "http://localhost:8000/historical?days=7"
```
```json
{
  "days": 7,
  "generated_at": "2026-06-24T21:16:17+00:00",
  "hours": [
    {
      "timestamp_utc": "2026-06-18T00:00:00+00:00",
      "solar_mw_actual": 0.0,
      "solar_mw_predicted": 0.0,
      "wind_mw_actual": 2063.7,
      "wind_mw_predicted": 2763.8
    }
  ]
}
```

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | pandas, requests |
| ML | scikit-learn, XGBoost, LightGBM, joblib |
| API | FastAPI, uvicorn |
| Storage | PostgreSQL 15 |
| Infra | Docker, docker-compose |
| EDA | matplotlib, seaborn, jupyter |
