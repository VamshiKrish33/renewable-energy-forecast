import numpy as np
import pandas as pd
from unittest.mock import patch


def _mock_forecast_df():
    idx = pd.date_range("2026-06-26", periods=24, freq="h", tz="UTC")
    return pd.DataFrame({
        "solar_mw_predicted": np.zeros(24),
        "solar_mw_lower":     np.zeros(24),
        "solar_mw_upper":     np.full(24, 882.2),
        "wind_mw_predicted":  np.full(24, 1000.0),
        "wind_mw_lower":      np.full(24, 0.0),
        "wind_mw_upper":      np.full(24, 2480.1),
    }, index=idx)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "timestamp" in d


def test_dashboard_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_metrics_structure(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    d = r.json()
    assert "solar" in d and "wind" in d
    assert "r2" in d["solar"]
    assert "mae" in d["wind"]
    assert d["solar"]["r2"] > 0.9


def test_historical_default_days(client):
    r = client.get("/historical")
    assert r.status_code == 200
    d = r.json()
    assert d["days"] == 7
    assert len(d["hours"]) == 7 * 24
    row = d["hours"][0]
    for key in ("solar_mw_actual", "solar_mw_predicted", "wind_mw_actual", "wind_mw_predicted"):
        assert key in row


def test_historical_days_validation(client):
    assert client.get("/historical?days=0").status_code == 400
    assert client.get("/historical?days=31").status_code == 400
    assert client.get("/historical?days=1").status_code == 200
    assert client.get("/historical?days=30").status_code == 200


def test_forecast_structure(client):
    with patch("src.api.predict_next_day", return_value=_mock_forecast_df()):
        r = client.get("/forecast")
    assert r.status_code == 200
    d = r.json()
    assert "forecast_date" in d
    assert len(d["hours"]) == 24
    assert "daily_totals" in d
    row = d["hours"][0]
    for key in ("solar_mw_predicted", "solar_mw_lower", "solar_mw_upper",
                "wind_mw_predicted",  "wind_mw_lower",  "wind_mw_upper"):
        assert key in row


def test_forecast_non_negative_predictions(client):
    with patch("src.api.predict_next_day", return_value=_mock_forecast_df()):
        r = client.get("/forecast")
    for row in r.json()["hours"]:
        assert row["solar_mw_predicted"] >= 0
        assert row["wind_mw_predicted"] >= 0
        assert row["solar_mw_lower"] >= 0
        assert row["wind_mw_lower"] >= 0
