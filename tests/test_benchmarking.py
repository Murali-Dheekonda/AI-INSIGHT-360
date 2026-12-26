
import pandas as pd
import pytest

from ml.model_benchmarking import _norm_high, _norm_low


def test_high_normalisation():
    values = pd.Series([10.0, 20.0, 30.0])
    result = _norm_high(values)

    assert result.tolist() == [0.0, 0.5, 1.0]


def test_low_normalisation():
    values = pd.Series([10.0, 20.0, 30.0])
    result = _norm_low(values)

    assert result.tolist() == [1.0, 0.5, 0.0]


@pytest.mark.parametrize(
    "normalise",
    [_norm_high, _norm_low],
)
def test_constant_values(normalise):
    values = pd.Series([5.0, 5.0, 5.0])
    result = normalise(values)

    assert result.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    "normalise",
    [_norm_high, _norm_low],
)
def test_normalisation_bounds(normalise):
    values = pd.Series([-100.0, 0.0, 50.0, 200.0])
    result = normalise(values)

    assert result.between(0.0, 1.0).all()


@pytest.mark.parametrize(
    "normalise",
    [_norm_high, _norm_low],
)
def test_single_model(normalise):
    values = pd.Series([100.0])
    result = normalise(values)

    assert result.iloc[0] == 1.0


@pytest.mark.parametrize(
    "normalise",
    [_norm_high, _norm_low],
)
def test_index_preservation(normalise):
    values = pd.Series(
        [10.0, 20.0, 30.0],
        index=["model-a", "model-b", "model-c"],
    )

    result = normalise(values)

    assert result.index.equals(values.index)


def test_higher_quality_preferred():
    quality = pd.Series([0.75, 0.85, 0.95])
    result = _norm_high(quality)

    assert result.idxmax() == 2


def test_lower_latency_preferred():
    latency = pd.Series([1000.0, 2000.0, 3000.0])
    result = _norm_low(latency)

    assert result.idxmax() == 0


def test_lower_cost_preferred():
    cost = pd.Series([0.001, 0.005, 0.010])
    result = _norm_low(cost)

    assert result.idxmax() == 0
