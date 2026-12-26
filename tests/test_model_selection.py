
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ml import cost_forecasting as forecast


LAST_DATE = date(2026, 12, 26)


def test_naive_forecast():

    result = forecast.recursive_forecast(
        "naive-v3",
        [1, 2, 3, 4, 5, 6, 7],
        LAST_DATE,
        14,
    )

    assert result == [7.0] * 14


def test_seasonal_naive_forecast():

    history = [1, 2, 3, 4, 5, 6, 7]

    result = forecast.recursive_forecast(
        "seasonal-naive-v3",
        history,
        LAST_DATE,
        14,
    )

    assert result == history * 2


def test_moving_average_forecast():

    result = forecast.recursive_forecast(
        "moving-average-v3",
        [1, 2, 3, 4, 5, 6, 7],
        LAST_DATE,
        2,
    )

    assert result[0] == pytest.approx(4.0)
    assert result[1] == pytest.approx(31 / 7)


@pytest.mark.parametrize(
    "name",
    [
        "naive-v3",
        "moving-average-v3",
        "seasonal-naive-v3",
    ],
)
def test_forecast_output_integrity(name):

    history = [1, 2, 3, 4, 5, 6, 7]

    result = forecast.recursive_forecast(
        name,
        history,
        LAST_DATE,
        14,
    )

    assert len(result) == 14
    assert np.isfinite(result).all()
    assert all(value >= 0 for value in result)
    assert history == [1, 2, 3, 4, 5, 6, 7]


def test_unknown_model():

    with pytest.raises(ValueError, match="Unknown"):
        forecast.recursive_forecast(
            "invalid-model",
            [1] * 7,
            LAST_DATE,
            14,
        )


def test_insufficient_history():

    with pytest.raises(ValueError, match="seven"):
        forecast.recursive_forecast(
            "naive-v3",
            [1, 2, 3],
            LAST_DATE,
            14,
        )


def test_missing_xgboost_model():

    with pytest.raises(ValueError, match="required"):
        forecast.recursive_forecast(
            "xgboost-lag-v3",
            [1] * 7,
            LAST_DATE,
            14,
        )


def test_model_selection():

    daily = pd.DataFrame({
        "metric_date": pd.date_range(
            "2026-10-01",
            periods=40,
        ),
        "daily_cost_gbp": [1.0] * 40,
    })

    results, horizon, windows = (
        forecast.evaluate_models(daily, 14)
    )

    assert len(results) == 4
    assert horizon == 14
    assert windows >= 1

    assert results[0]["mae"] == min(
        row["mae"] for row in results
    )

    assert results[0]["model_version"] == "naive-v3"

    assert results[0]["mae"] == pytest.approx(0.0)


def test_invalid_prediction():

    with pytest.raises(ValueError, match="Invalid forecast"):
        forecast.recursive_forecast(
            "naive-v3",
            [1, 2, 3, 4, 5, 6, np.nan],
            LAST_DATE,
            14,
        )
