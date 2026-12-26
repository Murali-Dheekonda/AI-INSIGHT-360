
from datetime import date, timedelta
from unittest.mock import MagicMock

import numpy as np
import pytest

from ml import cost_forecasting as forecast


def historical_records(days=40):
    start = date(2026, 10, 1)

    return [
        (start + timedelta(days=i), float(i + 1))
        for i in range(days)
    ]


def mock_database(monkeypatch, records, horizon=14):

    connection = MagicMock()

    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = records

    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (horizon,)

    monkeypatch.setattr(
        forecast,
        "connect_db",
        lambda: connection,
    )

    return cursor


def test_feature_names():
    assert forecast.FEATURES == [
        "lag_1",
        "lag_7",
        "roll_7",
        "dow",
    ]


def test_model_configuration():
    model = forecast.build_model()
    params = model.get_params()

    assert params["n_estimators"] == 80
    assert params["max_depth"] == 3
    assert params["random_state"] == 42
    assert params["objective"] == "reg:squarederror"


@pytest.mark.parametrize("horizon", [0, -1, -14])
def test_invalid_forecast_horizon(horizon):

    with pytest.raises(ValueError, match="positive"):
        forecast.main(horizon_days=horizon)


def test_empty_historical_data(monkeypatch):

    mock_database(monkeypatch, [])

    with pytest.raises(ValueError, match="No historical"):
        forecast.main()


def test_insufficient_historical_data(monkeypatch):

    mock_database(monkeypatch, historical_records(10))

    with pytest.raises(ValueError, match="21 observed"):
        forecast.main()


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_historical_cost(monkeypatch, value):

    records = historical_records()
    records[5] = (records[5][0], value)

    mock_database(monkeypatch, records)

    with pytest.raises(ValueError, match="Invalid historical"):
        forecast.main()


def test_negative_historical_cost(monkeypatch):

    records = historical_records()
    records[5] = (records[5][0], -10.0)

    mock_database(monkeypatch, records)

    with pytest.raises(ValueError, match="Negative historical"):
        forecast.main()


def test_forecast_output(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        historical_records(),
    )

    result = forecast.main()

    assert result["forecast_days"] == 14
    assert result["saved_rows"] == 14
    assert result["model_version"] in forecast.MODELS

    rows = cursor.executemany.call_args.args[1]

    assert len(rows) == 14
    assert all(np.isfinite(row[1]) for row in rows)
    assert all(row[1] >= 0 for row in rows)

    last_date = historical_records()[-1][0]

    assert rows[0][0] == last_date + timedelta(days=1)
    assert rows[-1][0] == last_date + timedelta(days=14)


def test_validation_metrics(monkeypatch):

    mock_database(monkeypatch, historical_records())

    result = forecast.main()

    for metric in ["mae", "rmse", "baseline_mae"]:
        assert np.isfinite(result[metric])
        assert result[metric] >= 0


def test_missing_calendar_days(monkeypatch):

    records = historical_records()
    records.pop(10)
    records.pop(20)

    mock_database(monkeypatch, records)

    result = forecast.main()

    assert result["observed_days"] == 38
    assert result["missing_days"] == 2


def test_no_target_leakage(monkeypatch):

    mock_database(monkeypatch, historical_records())

    model = MagicMock()

    model.predict.side_effect = (
        lambda features: np.ones(len(features))
    )

    monkeypatch.setattr(
        forecast,
        "build_model",
        lambda: model,
    )

    forecast.main()

    features, targets = model.fit.call_args_list[0].args

    assert features["lag_1"].iloc[0] == 7.0
    assert features["lag_7"].iloc[0] == 1.0
    assert features["roll_7"].iloc[0] == 4.0
    assert targets.iloc[0] == 8.0

    np.testing.assert_allclose(
        features["lag_1"].to_numpy(),
        targets.to_numpy() - 1,
    )

    np.testing.assert_allclose(
        features["lag_7"].to_numpy(),
        targets.to_numpy() - 7,
    )

    np.testing.assert_allclose(
        features["roll_7"].to_numpy(),
        targets.to_numpy() - 4,
    )
