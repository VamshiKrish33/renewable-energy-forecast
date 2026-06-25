import pandas as pd


def test_historical_shape():
    from src.predict import predict_historical
    df = predict_historical(days=3)
    assert df.shape == (3 * 24, 4)


def test_historical_columns():
    from src.predict import predict_historical
    df = predict_historical(days=3)
    assert list(df.columns) == [
        "solar_mw_actual", "solar_mw_predicted",
        "wind_mw_actual",  "wind_mw_predicted",
    ]


def test_historical_no_nans():
    from src.predict import predict_historical
    df = predict_historical(days=3)
    assert not df.isnull().any().any()


def test_predictions_non_negative():
    from src.predict import predict_historical
    df = predict_historical(days=7)
    assert (df["solar_mw_predicted"] >= 0).all()
    assert (df["wind_mw_predicted"] >= 0).all()


def test_historical_index_is_datetime():
    from src.predict import predict_historical
    df = predict_historical(days=1)
    assert isinstance(df.index, pd.DatetimeIndex)
