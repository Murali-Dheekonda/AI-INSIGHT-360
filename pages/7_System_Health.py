
import sys
import os
import time
import socket
import platform
import importlib.metadata

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

from sqlalchemy import text

from src.dashboard.database import get_engine

st.set_page_config(
    page_title="System Health | AI-INSIGHT-360",
    page_icon="🛡️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]

# Page styling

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

st.title("System Health")

st.caption(
    "Service availability | Infrastructure diagnostics "
    "| Platform reliability"
)

# Sidebar configuration

st.sidebar.header("Monitoring Configuration")

api_url = st.sidebar.text_input(
    "FastAPI Documentation URL",
    value="http://127.0.0.1:8000/openapi.json",
)

prefect_url = st.sidebar.text_input(
    "Prefect Health Endpoint",
    value="http://127.0.0.1:4200/api/health",
)

kafka_host = st.sidebar.text_input(
    "Kafka Host",
    value="127.0.0.1",
)

kafka_port = st.sidebar.number_input(
    "Kafka Port",
    min_value=1,
    max_value=65535,
    value=9092,
)

if st.sidebar.button(
    "Refresh System Health",
    width="stretch",
):
    st.cache_data.clear()
    st.rerun()


# PostgreSQL diagnostics

@st.cache_data(ttl=30)
def database_health():

    result = {
        "connected": False,
        "response_ms": None,
        "database_size": "Unavailable",
        "connections": None,
        "version": "Unavailable",
        "tables": None,
    }

    try:

        start = time.perf_counter()

        with get_engine().connect() as conn:

            conn.execute(text("SELECT 1"))

            result["response_ms"] = round(
                (time.perf_counter() - start) * 1000,
                2,
            )

            result["connected"] = True

            result["database_size"] = conn.execute(
                text("""
                    SELECT pg_size_pretty(
                        pg_database_size(
                            current_database()
                        )
                    )
                """)
            ).scalar()

            result["connections"] = conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM pg_stat_activity
                    WHERE datname = current_database()
                """)
            ).scalar()

            result["version"] = conn.execute(
                text("SHOW server_version")
            ).scalar()

            result["tables"] = conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                    AND table_type = 'BASE TABLE'
                """)
            ).scalar()

    except Exception as exc:

        result["error"] = type(exc).__name__

    return result


# HTTP service checks

@st.cache_data(ttl=30)
def check_http(url, validate_openapi=False):

    try:

        start = time.perf_counter()

        response = requests.get(
            url,
            timeout=3,
            allow_redirects=False,
        )

        elapsed = round(
            (time.perf_counter() - start) * 1000,
            2,
        )

        if validate_openapi:

            if response.status_code == 200:

                try:

                    schema = response.json()

                    if (
                        isinstance(schema, dict)
                        and "openapi" in schema
                        and "paths" in schema
                    ):

                        status = "OpenAPI Available"

                    else:

                        status = "Unexpected Response"

                except ValueError:

                    status = "Unexpected Response"

            else:

                status = (
                    f"HTTP {response.status_code}"
                )

        else:

            status = (
                f"HTTP {response.status_code}"
            )

        return status, elapsed

    except requests.RequestException:

        return "Unavailable", None


# TCP connectivity checks

@st.cache_data(ttl=30)
def check_tcp(host, port):

    try:

        start = time.perf_counter()

        with socket.create_connection(
            (host, int(port)),
            timeout=2,
        ):
            pass

        elapsed = round(
            (time.perf_counter() - start) * 1000,
            2,
        )

        return "Port Reachable", elapsed

    except OSError:

        return "Unavailable", None


# Collect diagnostics

db = database_health()

api_status, api_latency = check_http(
    api_url,
    validate_openapi=True,
)

prefect_status, prefect_latency = check_http(
    prefect_url,
)

kafka_status, kafka_latency = check_tcp(
    kafka_host,
    kafka_port,
)

if db["connected"]:

    st.sidebar.success("PostgreSQL Connected")

else:

    st.sidebar.error("PostgreSQL Unavailable")


# System overview

st.subheader("Health Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Database Status",
    "Online" if db["connected"] else "Offline",
)

c2.metric(
    "Database Response",
    (
        f'{db["response_ms"]:.2f} ms'
        if db["response_ms"] is not None
        else "N/A"
    ),
)

c3.metric(
    "Database Size",
    db["database_size"],
)

c4.metric(
    "Database Connections",
    (
        db["connections"]
        if db["connections"] is not None
        else "N/A"
    ),
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Python Version",
    platform.python_version(),
)

c6.metric(
    "Database Tables",
    (
        db["tables"]
        if db["tables"] is not None
        else "N/A"
    ),
)

c7.metric(
    "FastAPI Schema",
    (
        "Available"
        if api_status == "OpenAPI Available"
        else "Unverified"
    ),
)

c8.metric(
    "Dashboard Runtime",
    "Running",
)

st.divider()


# Service availability

st.subheader("Service Status")

services = [
    {
        "Service": "Streamlit",
        "Status": "Running",
        "Response (ms)": None,
        "Purpose": "Monitoring dashboard",
    },
    {
        "Service": "PostgreSQL",
        "Status": (
            "Connected"
            if db["connected"]
            else "Unavailable"
        ),
        "Response (ms)": db["response_ms"],
        "Purpose": "Telemetry data warehouse",
    },
    {
        "Service": "FastAPI",
        "Status": api_status,
        "Response (ms)": api_latency,
        "Purpose": "Telemetry ingestion API",
    },
    {
        "Service": "Apache Kafka",
        "Status": kafka_status,
        "Response (ms)": kafka_latency,
        "Purpose": "Event streaming",
    },
    {
        "Service": "Prefect",
        "Status": prefect_status,
        "Response (ms)": prefect_latency,
        "Purpose": "Workflow orchestration",
    },
]

for service in services:

    with st.container(border=True):

        left, middle, right = st.columns(
            [2, 2, 1]
        )

        with left:

            st.markdown(
                f'**{service["Service"]}**'
            )

            st.caption(service["Purpose"])

        with middle:

            status = service["Status"]

            if status in [
                "Running",
                "Connected",
                "OpenAPI Available",
            ]:

                st.success(status)

            elif (
                status == "Port Reachable"
                or status.startswith("HTTP")
            ):

                st.info(status)

            else:

                st.warning(status)

        with right:

            latency = service["Response (ms)"]

            st.caption("Response Time")

            st.write(
                f"{latency:.2f} ms"
                if latency is not None
                else "N/A"
            )

st.caption(
    "HTTP and TCP checks indicate endpoint "
    "reachability only. They do not verify "
    "successful Kafka message processing or "
    "Prefect workflow execution."
)

st.divider()


# Repository component checks

st.subheader("Platform Components")

components = {
    "Executive Dashboard":
        "app.py",

    "Database Connector":
        "src/dashboard/database.py",

    "Database Schema":
        "sql/schema.sql",

    "Docker Configuration":
        "docker-compose.yml",

    "Anomaly Detection":
        "ml/anomaly_detection.py",

    "Cost Forecasting":
        "ml/cost_forecasting.py",

    "Model Benchmarking":
        "ml/model_benchmarking.py",

    "FastAPI Ingestion":
        "src/ingestion/api.py",

    "Kafka Producer":
        "src/streaming/trace_producer.py",

    "Kafka Consumer":
        "src/streaming/trace_consumer.py",

    "Prefect Pipeline":
        "src/orchestration/pipeline.py",

    "RAG Engine":
        "src/agents/rag_agent.py",

    "LLM Evaluation":
        "src/evaluation/evaluate_traces.py",

    "AI Assistant":
        "pages/5_AI_Assistant.py",

    "Tableau Analytics":
        "pages/6_Tableau_Analytics.py",

    "System Health":
        "pages/7_System_Health.py",
}

component_rows = []

for name, relative_path in components.items():

    path = ROOT / relative_path

    available = (
        path.is_file()
        and path.stat().st_size > 0
    )

    component_rows.append({
        "Component": name,
        "Status": (
            "Available"
            if available
            else "Missing or Empty"
        ),
        "Repository Path": relative_path,
    })

component_df = pd.DataFrame(component_rows)

available_count = int(
    (component_df["Status"] == "Available").sum()
)

total_components = len(component_df)

st.metric(
    "Repository Components Available",
    f"{available_count}/{total_components}",
)

st.progress(
    available_count / total_components
)

st.dataframe(
    component_df,
    width="stretch",
    hide_index=True,
)

st.caption(
    "Component availability confirms file presence, "
    "not successful execution or test coverage."
)

st.divider()


# Python dependency inventory

st.subheader("Dependencies")

packages = [
    ("Streamlit", "streamlit"),
    ("Pandas", "pandas"),
    ("NumPy", "numpy"),
    ("Plotly", "plotly"),
    ("SQLAlchemy", "sqlalchemy"),
    ("PostgreSQL Driver", "psycopg2-binary"),
    ("Scikit-learn", "scikit-learn"),
    ("XGBoost", "xgboost"),
    ("FastAPI", "fastapi"),
    ("Uvicorn", "uvicorn"),
    ("OpenAI SDK", "openai"),
    ("Python Dotenv", "python-dotenv"),
    ("Requests", "requests"),
    ("Pytest", "pytest"),
    ("Kafka Python", "kafka-python"),
    ("Confluent Kafka", "confluent-kafka"),
    ("Prefect", "prefect"),
]

dependency_rows = []

for display_name, package in packages:

    try:

        version = importlib.metadata.version(
            package
        )

        status = "Installed"

    except importlib.metadata.PackageNotFoundError:

        version = "N/A"

        status = "Not Installed Locally"

    dependency_rows.append({
        "Technology": display_name,
        "Version": version,
        "Status": status,
    })

dependency_df = pd.DataFrame(
    dependency_rows
)

st.dataframe(
    dependency_df,
    width="stretch",
    hide_index=True,
)

st.divider()


# Runtime diagnostics

st.subheader("Runtime Environment")

runtime_df = pd.DataFrame([
    {
        "Property": "Operating System",
        "Value": platform.system(),
    },
    {
        "Property": "OS Release",
        "Value": platform.release(),
    },
    {
        "Property": "Architecture",
        "Value": platform.machine(),
    },
    {
        "Property": "Python Version",
        "Value": platform.python_version(),
    },
    {
        "Property": "CPU Logical Cores",
        "Value": str(os.cpu_count()),
    },
    {
        "Property": "Virtual Environment",
        "Value": (
            "Active"
            if sys.prefix != sys.base_prefix
            else "Not Active"
        ),
    },
    {
        "Property": "PostgreSQL Version",
        "Value": str(db["version"]),
    },
    {
        "Property": "Database Password",
        "Value": (
            "Configured"
            if os.getenv("DB_PASSWORD")
            else "Not Configured"
        ),
    },
])

st.dataframe(
    runtime_df,
    width="stretch",
    hide_index=True,
)

st.divider()


# Downloadable diagnostic report

st.subheader("Diagnostics Report")

report = pd.DataFrame(services)

report["Checked At UTC"] = datetime.now(
    timezone.utc
).isoformat()

st.download_button(
    "Download System Health Report",
    data=report.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="ai360_system_health.csv",
    mime="text/csv",
    width="stretch",
)

st.info(
    "System diagnostics are refreshed when "
    "the page reruns, with a 30-second cache. "
    "Continuous background monitoring is "
    "not enabled."
)

st.divider()

st.caption(
    "AI-INSIGHT-360 | System Health"
)

st.caption(
    "Developed by Murali Dheekonda"
)
