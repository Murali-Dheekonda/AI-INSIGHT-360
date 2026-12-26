
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.orchestration import pipeline


@pytest.fixture(autouse=True)
def mock_logger(monkeypatch):

    logger = MagicMock()

    monkeypatch.setattr(
        pipeline,
        "get_run_logger",
        lambda: logger,
    )

    return logger


def mock_database(monkeypatch, responses):

    connection = MagicMock()

    connection.__enter__.return_value = connection

    connection.execute.return_value.fetchone.side_effect = (
        responses
    )

    monkeypatch.setattr(
        pipeline,
        "connect_db",
        lambda: connection,
    )

    return connection


# -------------------------------------
# Database health tests
# -------------------------------------

def test_database_health_success(monkeypatch):

    mock_database(monkeypatch, [(1,)])

    assert pipeline.database_health.fn() is True


def test_database_health_failure(monkeypatch):

    mock_database(monkeypatch, [(0,)])

    with pytest.raises(RuntimeError):
        pipeline.database_health.fn()


def test_database_connection_failure(monkeypatch):

    def unavailable():
        raise ConnectionError("Database unavailable")

    monkeypatch.setattr(
        pipeline,
        "connect_db",
        unavailable,
    )

    with pytest.raises(ConnectionError):
        pipeline.database_health.fn()


# -------------------------------------
# Data quality tests
# -------------------------------------

def test_data_quality_success(monkeypatch):

    mock_database(
        monkeypatch,
        [(3101, 3101, 100, 100)],
    )

    result = pipeline.validate_data.fn()

    assert result["total_traces"] == 3101
    assert result["unique_traces"] == 3101
    assert result["kafka_records"] == 100
    assert result["unique_kafka_sessions"] == 100


@pytest.mark.parametrize(
    "records",
    [
        (0, 0, 0, 0),
        (3101, 3100, 100, 100),
        (3101, 3101, 100, 99),
    ],
)
def test_data_quality_failure(monkeypatch, records):

    mock_database(monkeypatch, [records])

    with pytest.raises((ValueError, RuntimeError)):
        pipeline.validate_data.fn()


# -------------------------------------
# Subprocess execution tests
# -------------------------------------

def test_module_execution_success(monkeypatch):

    runner = MagicMock(
        return_value=SimpleNamespace(
            returncode=0,
            stdout="Execution successful",
            stderr="",
        )
    )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        runner,
    )

    assert pipeline.execute_module(
        "ml.cost_forecasting"
    ) is True

    runner.assert_called_once()

    args, kwargs = runner.call_args

    assert args[0] == [
        pipeline.sys.executable,
        "-m",
        "ml.cost_forecasting",
    ]

    assert kwargs["timeout"] == 300
    assert kwargs["capture_output"] is True
    assert kwargs["cwd"] == pipeline.ROOT


def test_module_execution_failure(monkeypatch):

    runner = MagicMock(
        return_value=SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="Execution failed",
        )
    )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        runner,
    )

    with pytest.raises(
        RuntimeError,
        match="exit code 1",
    ):
        pipeline.execute_module(
            "ml.cost_forecasting"
        )


def test_module_execution_timeout(monkeypatch):

    runner = MagicMock(
        side_effect=subprocess.TimeoutExpired(
            cmd="test-module",
            timeout=300,
        )
    )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        runner,
    )

    with pytest.raises(subprocess.TimeoutExpired):
        pipeline.execute_module("test-module")


# -------------------------------------
# ML task routing tests
# -------------------------------------

@pytest.mark.parametrize(
    "task_function,module_name",
    [
        (
            pipeline.run_anomaly_detection,
            "ml.anomaly_detection",
        ),
        (
            pipeline.run_cost_forecasting,
            "ml.cost_forecasting",
        ),
        (
            pipeline.run_model_benchmarking,
            "ml.model_benchmarking",
        ),
    ],
)
def test_ml_task_routing(
    monkeypatch,
    task_function,
    module_name,
):

    executor = MagicMock(return_value=True)

    monkeypatch.setattr(
        pipeline,
        "execute_module",
        executor,
    )

    assert task_function.fn() is True

    executor.assert_called_once_with(module_name)


# -------------------------------------
# ML output validation tests
# -------------------------------------

def test_ml_output_validation_success(monkeypatch):

    mock_database(
        monkeypatch,
        [
            (129, 11),
            (14,),
            (4,),
            (0,),
        ],
    )

    result = pipeline.validate_ml_outputs.fn()

    assert result == {
        "anomaly_records": 129,
        "detected_anomalies": 11,
        "forecast_records": 14,
        "benchmarked_models": 4,
        "invalid_forecasts": 0,
    }


@pytest.mark.parametrize(
    "responses,error_message",
    [
        (
            [(0, 0), (14,), (4,), (0,)],
            "Anomaly detection output is empty",
        ),
        (
            [(129, 11), (13,), (4,), (0,)],
            "Expected exactly 14 forecast records",
        ),
        (
            [(129, 11), (14,), (0,), (0,)],
            "Model benchmarking output is empty",
        ),
        (
            [(129, 11), (14,), (4,), (1,)],
            "Invalid forecast values detected",
        ),
    ],
)
def test_ml_output_validation_failure(
    monkeypatch,
    responses,
    error_message,
):

    mock_database(monkeypatch, responses)

    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        pipeline.validate_ml_outputs.fn()


# -------------------------------------
# Pipeline summary tests
# -------------------------------------

def test_pipeline_summary():

    data_metrics = {
        "total_traces": 3101,
        "unique_traces": 3101,
        "kafka_records": 100,
        "unique_kafka_sessions": 100,
    }

    ml_metrics = {
        "anomaly_records": 129,
        "detected_anomalies": 11,
        "forecast_records": 14,
        "benchmarked_models": 4,
        "invalid_forecasts": 0,
    }

    result = pipeline.pipeline_summary.fn(
        data_metrics,
        ml_metrics,
    )

    assert result == {
        **data_metrics,
        **ml_metrics,
        "pipeline_status": "SUCCESS",
    }


def test_ml_task_retry_configuration():

    tasks = [
        pipeline.run_anomaly_detection,
        pipeline.run_cost_forecasting,
        pipeline.run_model_benchmarking,
    ]

    for task in tasks:

        assert task.retries == 1
        assert task.retry_delay_seconds == 10
