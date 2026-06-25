-- Renewable Energy Forecast — PostgreSQL Schema

CREATE TABLE IF NOT EXISTS forecasts (
    id              SERIAL PRIMARY KEY,
    forecast_date   DATE        NOT NULL,
    timestamp_utc   TIMESTAMPTZ NOT NULL,
    solar_mw        NUMERIC(10, 2),
    wind_mw         NUMERIC(10, 2),
    model_version   TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_forecasts_ts
    ON forecasts (forecast_date, timestamp_utc);

CREATE TABLE IF NOT EXISTS actuals (
    id                SERIAL PRIMARY KEY,
    timestamp_utc     TIMESTAMPTZ NOT NULL UNIQUE,
    solar_mw          NUMERIC(10, 2),
    wind_onshore_mw   NUMERIC(10, 2),
    wind_offshore_mw  NUMERIC(10, 2),
    created_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id           SERIAL PRIMARY KEY,
    model_name   TEXT        NOT NULL,
    target       TEXT        NOT NULL,
    mae          NUMERIC(10, 3),
    rmse         NUMERIC(10, 3),
    r2           NUMERIC(8, 6),
    test_days    INTEGER,
    trained_at   TIMESTAMPTZ DEFAULT NOW()
);

-- Seed latest training results
INSERT INTO model_metrics (model_name, target, mae, rmse, r2, test_days) VALUES
    ('LightGBM',          'solar',      528.4,  882.2, 0.958500, 14),
    ('RandomForest',      'solar',      529.1,  891.0, 0.957700, 14),
    ('XGBoost',           'solar',      544.7,  920.7, 0.954800, 14),
    ('LinearRegression',  'solar',      649.1, 1010.0, 0.945600, 14),
    ('LinearRegression',  'wind',      1188.7, 1480.1, 0.635900, 14),
    ('RandomForest',      'wind',      1411.6, 1739.7, 0.496900, 14),
    ('XGBoost',           'wind',      1469.1, 1812.5, 0.453900, 14),
    ('LightGBM',          'wind',      1501.4, 1859.4, 0.425300, 14)
ON CONFLICT DO NOTHING;
