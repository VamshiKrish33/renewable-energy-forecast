from src.features import build_features, FEATURE_COLS


def test_output_shapes_consistent():
    X, y_solar, y_wind = build_features()
    assert len(X) == len(y_solar) == len(y_wind)


def test_feature_count():
    X, _, _ = build_features()
    assert X.shape[1] == len(FEATURE_COLS)


def test_column_names():
    X, _, _ = build_features()
    assert list(X.columns) == FEATURE_COLS


def test_no_nans():
    X, y_solar, y_wind = build_features()
    assert not X.isnull().any().any()
    assert y_solar.notna().all()
    assert y_wind.notna().all()


def test_targets_non_negative():
    _, y_solar, y_wind = build_features()
    assert (y_solar >= 0).all()
    assert (y_wind >= 0).all()


def test_lag_features_present():
    X, _, _ = build_features()
    for col in ["solar_lag_24h", "solar_lag_48h", "wind_lag_24h", "wind_lag_48h"]:
        assert col in X.columns


def test_minimum_rows():
    X, _, _ = build_features()
    assert len(X) >= 7 * 24, "Need at least 7 days of data after lag dropna"
