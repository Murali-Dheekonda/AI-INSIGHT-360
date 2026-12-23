from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except ImportError:  # Allows syntax/import checks in lightweight local envs
    DAG = None
    BashOperator = None

DEFAULT_ARGS = {
    "owner": "ai-insight-360",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

if DAG is not None:
    with DAG(
        dag_id="ai_insight_360_pipeline",
        default_args=DEFAULT_ARGS,
        description="Daily trace ingestion, ML analytics, and RAG evaluation",
        schedule="@daily",
        start_date=datetime(2026, 12, 1),
        catchup=False,
        tags=["ai-insight-360", "observability"],
    ) as dag:
        ingest_traces = BashOperator(
            task_id="ingest_traces",
            bash_command="python src/ingestion/generate_synthetic_traces.py",
        )
        run_anomaly_detection = BashOperator(
            task_id="run_anomaly_detection",
            bash_command="python ml/anomaly_detection.py",
        )
        run_cost_forecasting = BashOperator(
            task_id="run_cost_forecasting",
            bash_command="python ml/cost_forecasting.py",
        )
        run_model_benchmarking = BashOperator(
            task_id="run_model_benchmarking",
            bash_command="python ml/model_benchmarking.py",
        )
        evaluate_rag_traces = BashOperator(
            task_id="evaluate_rag_traces",
            bash_command="python -m src.evaluation.evaluate_traces",
        )

        ingest_traces >> [run_anomaly_detection, run_cost_forecasting] >> run_model_benchmarking >> evaluate_rag_traces
