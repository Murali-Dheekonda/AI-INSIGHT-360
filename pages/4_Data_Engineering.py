
from pathlib import Path
from time import perf_counter

import pandas as pd
import plotly.express as px
import streamlit as st

from sqlalchemy import text
from src.dashboard.database import (
    get_engine,
    check_database,
    load_traces,
)

st.set_page_config(
    page_title="Data Engineering | AI-INSIGHT-360",
    page_icon="⚙️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E4E0;
    padding: 16px;
    border-radius: 8px;
}
[data-testid="stMetricValue"] {
    color: #42658B;
}
</style>
""", unsafe_allow_html=True)

st.title("Data Pipelines")

st.caption(
    "PostgreSQL | ETL | FastAPI | Kafka | Prefect "
    "| Synthetic AI telemetry"
)

if not check_database():
    st.error("PostgreSQL connection unavailable.")
    st.stop()

st.sidebar.success("PostgreSQL Connected")

if st.sidebar.button(
    "Refresh Pipeline Metrics",
    width="stretch"
):
    st.cache_data.clear()
    st.rerun()


@st.cache_data(ttl=60)
def load_database_inventory():

    tables = [
        "dim_agents",
        "dim_models",
        "fact_traces",
        "fact_spans",
        "fact_evaluations",
        "ml_daily_anomalies",
        "ml_cost_forecasts",
        "ml_model_recommendations",
    ]

    records = []

    with get_engine().connect() as conn:

        conn.execute(
            text("SET TRANSACTION READ ONLY")
        )

        for table in tables:

            count = conn.execute(
                text(
                    f"SELECT COUNT(*) "
                    f"FROM public.{table}"
                )
            ).scalar()

            size = conn.execute(
                text("""
                    SELECT pg_total_relation_size(
                        CAST(:relation AS regclass)
                    )
                """),
                {"relation": f"public.{table}"},
            ).scalar()

            records.append({
                "table_name": table,
                "row_count": count,
                "size_kb": round(size / 1024, 2),
            })

    return pd.DataFrame(records)


@st.cache_data(ttl=60)
def load_quality_metrics():

    queries = {
        "Duplicate Trace IDs": """
            SELECT COUNT(*) - COUNT(DISTINCT trace_id)
            FROM public.fact_traces
        """,

        "Missing Agent References": """
            SELECT COUNT(*)
            FROM public.fact_traces t
            LEFT JOIN public.dim_agents a
                ON t.agent_id = a.agent_id
            WHERE a.agent_id IS NULL
        """,

        "Orphan Span Records": """
            SELECT COUNT(*)
            FROM public.fact_spans s
            LEFT JOIN public.fact_traces t
                ON s.trace_id = t.trace_id
            WHERE t.trace_id IS NULL
        """,

        "Orphan Evaluation Records": """
            SELECT COUNT(*)
            FROM public.fact_evaluations e
            LEFT JOIN public.fact_traces t
                ON e.trace_id = t.trace_id
            WHERE t.trace_id IS NULL
        """,

        "Negative Trace Latency": """
            SELECT COUNT(*)
            FROM public.fact_traces
            WHERE total_latency_ms < 0
        """,

        "Negative Span Cost": """
            SELECT COUNT(*)
            FROM public.fact_spans
            WHERE cost_gbp < 0
        """,

        "Missing Trace Timestamps": """
            SELECT COUNT(*)
            FROM public.fact_traces
            WHERE start_time IS NULL
        """,

        "Missing Model References": """
            SELECT COUNT(*)
            FROM public.fact_spans s
            LEFT JOIN public.dim_models m
                ON s.model_id = m.model_id
            WHERE s.model_id IS NOT NULL
              AND m.model_id IS NULL
        """,
    }

    results = []

    with get_engine().connect() as conn:

        conn.execute(
            text("SET TRANSACTION READ ONLY")
        )

        for name, query in queries.items():

            violations = conn.execute(
                text(query)
            ).scalar()

            results.append({
                "validation_check": name,
                "violations": violations,
                "status": (
                    "PASS"
                    if violations == 0
                    else "FAIL"
                ),
            })

    return pd.DataFrame(results)


try:

    started = perf_counter()

    with get_engine().connect() as conn:
        conn.execute(text("SELECT 1"))

    response_ms = (
        perf_counter() - started
    ) * 1000

    inventory = load_database_inventory()
    quality = load_quality_metrics()
    traces = load_traces().copy()

except Exception as exc:

    st.error(f"Unable to load pipeline metrics: {exc}")
    st.stop()


# Infrastructure KPIs

total_rows = inventory["row_count"].sum()

passed_checks = (
    quality["status"] == "PASS"
).sum()

failed_checks = (
    quality["status"] == "FAIL"
).sum()

quality_pass_rate = (
    passed_checks / len(quality) * 100
)

total_storage = inventory["size_kb"].sum()

st.subheader("Infrastructure Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Database Tables",
    len(inventory)
)

c2.metric(
    "Total Database Rows",
    f"{total_rows:,}"
)

c3.metric(
    "Database Check Time",
    f"{response_ms:.2f} ms"
)

c4.metric(
    "Validation Pass Rate",
    f"{quality_pass_rate:.1f}%"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Unique AI Traces",
    f'{traces["trace_id"].nunique():,}'
)

c6.metric(
    "Table Storage",
    f"{total_storage / 1024:.2f} MB"
)

c7.metric(
    "Passed Quality Checks",
    int(passed_checks)
)

c8.metric(
    "Failed Quality Checks",
    int(failed_checks)
)

if failed_checks == 0:
    st.success(
        "All configured data quality checks passed."
    )
else:
    st.warning(
        f"{failed_checks} data quality checks "
        "require investigation."
    )

st.divider()

# Architecture

st.subheader("Pipeline Architecture")

st.caption(
    "Logical architecture of the repository. "
    "This diagram does not confirm that every "
    "service is currently running."
)

st.graphviz_chart("""
digraph Pipeline {

    graph [
        bgcolor="#F7F7F2",
        rankdir=TB,
        pad=0.4,
        nodesep=0.5,
        ranksep=0.7
    ];

    node [
        shape=box,
        style="rounded,filled",
        fillcolor="#FFFFFF",
        color="#42658B",
        fontcolor="white",
        fontname="Arial",
        margin=0.2
    ];

    edge [
        color="#64748B",
        fontcolor="white"
    ];

    Source [label="Synthetic AI Telemetry"];
    API [label="FastAPI Ingestion"];
    Kafka [label="Kafka Streaming"];
    Consumer [label="Kafka Consumer"];
    DB [label="PostgreSQL Data Warehouse"];
    Prefect [label="Prefect Orchestration"];
    ML [label="ML Analytics Pipelines"];
    BI [label="Tableau Analytics"];
    UI [label="Streamlit Dashboard"];
    RAG [label="RAG / AI Assistant"];

    Source -> API;
    Source -> Kafka;
    API -> DB;
    Kafka -> Consumer;
    Consumer -> API;
    Prefect -> ML;
    DB -> ML;
    ML -> DB;
    DB -> BI;
    DB -> UI;
    DB -> RAG;
    RAG -> UI;
}
""", width="stretch")

st.divider()

# Ingestion volume

st.subheader("Telemetry Volume & Throughput")

traces["start_time"] = pd.to_datetime(
    traces["start_time"],
    utc=True,
    errors="coerce"
)

traces = traces.dropna(
    subset=["start_time"]
)

traces["date"] = (
    traces["start_time"].dt.date
)

daily = traces.groupby(
    "date",
    as_index=False
).agg(
    total_traces=("trace_id", "nunique")
)

if not daily.empty:

    fig = px.area(
        daily,
        x="date",
        y="total_traces",
        title="Daily Telemetry Volume",
        template="plotly_white",
        color_discrete_sequence=["#42658B"],
        labels={
            "date": "Date",
            "total_traces": "Unique AI Traces",
        },
    )

    fig.update_layout(height=400)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Volume is based on trace timestamps, "
        "not measured ingestion processing speed."
    )

# Database inventory

st.divider()
st.subheader("Database Tables")

left, right = st.columns(2)

with left:

    fig = px.bar(
        inventory.sort_values("row_count"),
        x="row_count",
        y="table_name",
        orientation="h",
        title="Database Rows by Table",
        template="plotly_white",
        color_discrete_sequence=["#42658B"],
        labels={
            "row_count": "Rows",
            "table_name": "Table",
        },
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, width="stretch")

with right:

    fig = px.bar(
        inventory.sort_values("size_kb"),
        x="size_kb",
        y="table_name",
        orientation="h",
        title="Storage Utilisation by Table",
        template="plotly_white",
        color_discrete_sequence=["#7776A8"],
        labels={
            "size_kb": "Storage (KB)",
            "table_name": "Table",
        },
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, width="stretch")

st.dataframe(
    inventory,
    width="stretch",
    hide_index=True,
)

# Data quality

st.divider()
st.subheader("Data Quality Checks")

st.caption(
    "Read-only SQL validation checks executed "
    "against the PostgreSQL database."
)

for _, row in quality.iterrows():

    if row["status"] == "PASS":

        st.success(
            f'{row["validation_check"]}: '
            f'{row["violations"]} violations'
        )

    else:

        st.error(
            f'{row["validation_check"]}: '
            f'{row["violations"]} violations'
        )

st.dataframe(
    quality,
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download Data Quality Report",
    data=quality.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="data_quality_report.csv",
    mime="text/csv",
)

# Repository components

st.divider()
st.subheader("Pipeline Components")

components = [
    (
        "FastAPI Ingestion",
        "src/ingestion/api.py"
    ),
    (
        "Synthetic Trace Generator",
        "src/ingestion/generate_synthetic_traces.py"
    ),
    (
        "Kafka Producer",
        "src/streaming/trace_producer.py"
    ),
    (
        "Kafka Consumer",
        "src/streaming/trace_consumer.py"
    ),
    (
        "Prefect Flow",
        "src/orchestration/pipeline.py"
    ),
    (
        "Isolation Forest",
        "ml/anomaly_detection.py"
    ),
    (
        "XGBoost Forecasting",
        "ml/cost_forecasting.py"
    ),
    (
        "Model Benchmarking",
        "ml/model_benchmarking.py"
    ),
    (
        "AI Evaluation Pipeline",
        "src/evaluation/evaluate_traces.py"
    ),
    (
        "RAG Agent",
        "src/agents/rag_agent.py"
    ),
]

component_records = []

for name, path in components:

    exists = (ROOT / path).is_file()

    component_records.append({
        "component": name,
        "source_file": path,
        "source_status": (
            "Available"
            if exists
            else "Missing"
        ),
        "runtime_status": "Not verified",
    })

component_df = pd.DataFrame(
    component_records
)

st.dataframe(
    component_df,
    width="stretch",
    hide_index=True,
)

st.info(
    "Source file availability does not prove "
    "that a pipeline or service is running. "
    "Kafka, Prefect and FastAPI runtime checks "
    "will be verified separately."
)

st.download_button(
    "Download Pipeline Inventory",
    data=component_df.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="pipeline_inventory.csv",
    mime="text/csv",
)

st.caption(
    "AI-INSIGHT-360 | Data Engineering"
)

st.caption(
    "Developed by Murali Dheekonda"
)
