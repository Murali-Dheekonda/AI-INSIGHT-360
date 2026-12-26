
import sys
import subprocess
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE

from src.db_config import connect_db


ROOT = Path(__file__).resolve().parents[2]


@task(
    name="PostgreSQL Health Check",
    retries=2,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def database_health():

    logger = get_run_logger()

    with connect_db() as conn:
        result = conn.execute("SELECT 1").fetchone()

    if result[0] != 1:
        raise RuntimeError("Database health check failed")

    logger.info("PostgreSQL connection successful")

    return True


@task(
    name="Data Quality Validation",
    retries=2,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def validate_data():

    logger = get_run_logger()

    query = """
        SELECT
            COUNT(*),
            COUNT(DISTINCT trace_id),
            COUNT(*) FILTER (
                WHERE session_id LIKE 'kafka-%'
            ),
            COUNT(DISTINCT session_id) FILTER (
                WHERE session_id LIKE 'kafka-%'
            )
        FROM fact_traces
    """

    with connect_db() as conn:
        row = conn.execute(query).fetchone()

    metrics = {
        "total_traces": row[0],
        "unique_traces": row[1],
        "kafka_records": row[2],
        "unique_kafka_sessions": row[3],
    }

    for key, value in metrics.items():
        logger.info(f"{key}: {value}")

    if metrics["total_traces"] == 0:
        raise ValueError("No trace records found")

    if metrics["total_traces"] != metrics["unique_traces"]:
        raise ValueError("Duplicate trace IDs detected")

    if (
        metrics["kafka_records"]
        != metrics["unique_kafka_sessions"]
    ):
        raise ValueError("Duplicate Kafka sessions detected")

    logger.info("All configured data quality checks passed")

    return metrics


def execute_module(module_name):

    logger = get_run_logger()

    logger.info(f"Executing module: {module_name}")

    result = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    if result.stdout:
        logger.info(result.stdout)

    if result.stderr:
        logger.warning(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"{module_name} failed with exit code "
            f"{result.returncode}"
        )

    logger.info(f"{module_name} completed successfully")

    return True


@task(
    name="Isolation Forest Anomaly Detection",
    retries=1,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def run_anomaly_detection():

    return execute_module("ml.anomaly_detection")


@task(
    name="Cost Forecasting",
    retries=1,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def run_cost_forecasting():

    return execute_module("ml.cost_forecasting")


@task(
    name="Model Benchmarking",
    retries=1,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def run_model_benchmarking():

    return execute_module("ml.model_benchmarking")


@task(
    name="ML Output Validation",
    cache_policy=NO_CACHE,
)
def validate_ml_outputs():

    logger = get_run_logger()

    with connect_db() as conn:

        anomaly_rows, flagged = conn.execute(
            """
            SELECT
                COUNT(*),
                COUNT(*) FILTER (WHERE is_anomaly)
            FROM ml_daily_anomalies
            """
        ).fetchone()

        forecast_rows = conn.execute(
            "SELECT COUNT(*) FROM ml_cost_forecasts"
        ).fetchone()[0]

        benchmark_rows = conn.execute(
            "SELECT COUNT(*) FROM ml_model_recommendations"
        ).fetchone()[0]

        invalid_forecasts = conn.execute(
            """
            SELECT COUNT(*)
            FROM ml_cost_forecasts
            WHERE predicted_cost_gbp IS NULL
               OR predicted_cost_gbp < 0
            """
        ).fetchone()[0]

    metrics = {
        "anomaly_records": anomaly_rows,
        "detected_anomalies": flagged,
        "forecast_records": forecast_rows,
        "benchmarked_models": benchmark_rows,
        "invalid_forecasts": invalid_forecasts,
    }

    for key, value in metrics.items():
        logger.info(f"{key}: {value}")

    if anomaly_rows == 0:
        raise ValueError("Anomaly detection output is empty")

    if forecast_rows != 14:
        raise ValueError("Expected exactly 14 forecast records")

    if benchmark_rows == 0:
        raise ValueError("Model benchmarking output is empty")

    if invalid_forecasts > 0:
        raise ValueError("Invalid forecast values detected")

    logger.info("All configured ML output checks passed")

    return metrics


@task(
    name="Pipeline Summary",
    cache_policy=NO_CACHE,
)
def pipeline_summary(data_metrics, ml_metrics):

    logger = get_run_logger()

    logger.info("=" * 55)
    logger.info("AI-INSIGHT-360 ANALYTICS PIPELINE")
    logger.info("=" * 55)

    for key, value in data_metrics.items():
        logger.info(f"{key}: {value}")

    for key, value in ml_metrics.items():
        logger.info(f"{key}: {value}")

    logger.info("Database health: PASSED")
    logger.info("Data quality: PASSED")
    logger.info("ML output validation: PASSED")
    logger.info("Pipeline status: SUCCESS")
    logger.info("=" * 55)

    return {
        **data_metrics,
        **ml_metrics,
        "pipeline_status": "SUCCESS",
    }


@flow(
    name="AI-INSIGHT-360 Enterprise Pipeline V2",
    log_prints=True,
)
def enterprise_pipeline():

    database_health()

    data_metrics = validate_data()

    anomaly = run_anomaly_detection.submit()
    forecast = run_cost_forecasting.submit()
    benchmark = run_model_benchmarking.submit()

    anomaly.result()
    forecast.result()
    benchmark.result()

    ml_metrics = validate_ml_outputs(
        wait_for=[anomaly, forecast, benchmark]
    )

    return pipeline_summary(
        data_metrics,
        ml_metrics,
    )


if __name__ == "__main__":
    enterprise_pipeline()
