
import pandas as pd
import plotly.express as px
import streamlit as st

from sqlalchemy import text
from src.dashboard.database import (
    get_engine,
    check_database,
)

st.set_page_config(
    page_title="Anomaly Detection | AI-INSIGHT-360",
    page_icon="🚨",
    layout="wide",
)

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

st.title("Anomaly Detection")

st.caption(
    "Isolation Forest | Operational risk analysis "
    "| Synthetic AI telemetry"
)

if not check_database():
    st.error("PostgreSQL connection unavailable.")
    st.stop()

st.sidebar.success("PostgreSQL Connected")


@st.cache_data(ttl=60)
def load_anomalies():
    query = """
        SELECT
            metric_date,
            agent_name,
            trace_count,
            avg_latency_ms,
            total_cost_gbp,
            error_rate,
            is_anomaly,
            anomaly_score
        FROM public.ml_daily_anomalies
        ORDER BY metric_date, agent_name
    """

    with get_engine().connect() as conn:
        conn.execute(
            text("SET TRANSACTION READ ONLY")
        )
        return pd.read_sql(text(query), conn)


if st.sidebar.button(
    "Refresh Anomaly Data",
    width="stretch"
):
    load_anomalies.clear()
    st.rerun()

try:
    df = load_anomalies()
except Exception as exc:
    st.error(f"Unable to load anomaly results: {exc}")
    st.stop()

if df.empty:
    st.warning(
        "No saved anomaly detection results. "
        "Run the anomaly detection pipeline first."
    )
    st.stop()

# Data preparation
df["metric_date"] = pd.to_datetime(
    df["metric_date"], errors="coerce"
)

df = df.dropna(subset=["metric_date"])

if df.empty:
    st.warning("No valid anomaly dates available.")
    st.stop()

numeric_columns = [
    "trace_count",
    "avg_latency_ms",
    "total_cost_gbp",
    "error_rate",
    "anomaly_score",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df["is_anomaly"] = (
    df["is_anomaly"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "t"])
)

df["classification"] = df["is_anomaly"].map({
    True: "Anomaly",
    False: "Normal",
})

df["error_rate_pct"] = df["error_rate"] * 100

# Filters
st.sidebar.header("Anomaly Filters")

agents = sorted(
    df["agent_name"].dropna().unique()
)

selected_agents = st.sidebar.multiselect(
    "AI Agent",
    agents,
    default=list(agents),
)

date_range = st.sidebar.date_input(
    "Date Range",
    value=(
        df["metric_date"].min().date(),
        df["metric_date"].max().date(),
    ),
    min_value=df["metric_date"].min().date(),
    max_value=df["metric_date"].max().date(),
)

if len(date_range) != 2:
    st.info("Select a complete date range.")
    st.stop()

start_date, end_date = date_range

df = df[
    df["agent_name"].isin(selected_agents)
    & (df["metric_date"].dt.date >= start_date)
    & (df["metric_date"].dt.date <= end_date)
].copy()

if df.empty:
    st.warning("No records match the filters.")
    st.stop()

anomalies = df[df["is_anomaly"]].copy()

total_records = len(df)
total_anomalies = len(anomalies)

anomaly_rate = (
    total_anomalies / total_records * 100
)

affected_agents = anomalies["agent_name"].nunique()

# Executive KPIs
st.subheader("Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Agent-Day Records",
    f"{total_records:,}"
)

c2.metric(
    "Detected Anomalies",
    f"{total_anomalies:,}"
)

c3.metric(
    "Anomaly Rate",
    f"{anomaly_rate:.2f}%"
)

c4.metric(
    "Affected AI Agents",
    affected_agents
)

if total_anomalies:
    st.warning(
        f"{total_anomalies} anomalous agent-day "
        f"records detected across "
        f"{affected_agents} AI agents."
    )
else:
    st.success(
        "No anomalies detected within "
        "the selected filters."
    )

st.divider()

# Daily anomaly timeline
st.subheader("Anomaly Timeline")

daily = df.groupby(
    "metric_date",
    as_index=False
).agg(
    anomalies=("is_anomaly", "sum"),
    records=("is_anomaly", "size"),
)

daily["normal"] = (
    daily["records"] - daily["anomalies"]
)

fig = px.bar(
    daily,
    x="metric_date",
    y=["normal", "anomalies"],
    title="Daily Normal vs Anomalous Records",
    template="plotly_white",
    color_discrete_sequence=[
        "#42658B",
        "#EF4444",
    ],
    labels={
        "metric_date": "Date",
        "value": "Agent-Day Records",
        "variable": "Classification",
    },
)

fig.update_layout(height=380)

st.plotly_chart(
    fig,
    width="stretch"
)

# Anomaly investigation
st.subheader("Risk Analysis")

left, right = st.columns(2)

colors = {
    "Normal": "#42658B",
    "Anomaly": "#EF4444",
}

with left:
    fig = px.scatter(
        df,
        x="avg_latency_ms",
        y="total_cost_gbp",
        color="classification",
        hover_data=[
            "agent_name",
            "metric_date",
            "anomaly_score",
        ],
        title="Latency vs Cost Anomalies",
        template="plotly_white",
        color_discrete_map=colors,
        labels={
            "avg_latency_ms": "Latency (ms)",
            "total_cost_gbp": "Daily Cost (£)",
        },
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.scatter(
        df,
        x="avg_latency_ms",
        y="error_rate_pct",
        color="classification",
        hover_data=[
            "agent_name",
            "metric_date",
            "anomaly_score",
        ],
        title="Latency vs Error Rate",
        template="plotly_white",
        color_discrete_map=colors,
        labels={
            "avg_latency_ms": "Latency (ms)",
            "error_rate_pct": "Error Rate (%)",
        },
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch")

# Agent risk ranking
st.divider()
st.subheader("Agent Risk Ranking")

agent_risk = df.groupby(
    "agent_name",
    as_index=False
).agg(
    total_records=("is_anomaly", "size"),
    anomalies=("is_anomaly", "sum"),
    avg_latency=("avg_latency_ms", "mean"),
    avg_error_rate=("error_rate_pct", "mean"),
    total_cost=("total_cost_gbp", "sum"),
)

agent_risk["anomaly_rate"] = (
    agent_risk["anomalies"]
    / agent_risk["total_records"]
    * 100
)

fig = px.bar(
    agent_risk.sort_values("anomaly_rate"),
    x="anomaly_rate",
    y="agent_name",
    orientation="h",
    title="Anomaly Rate by AI Agent",
    template="plotly_white",
    color="anomaly_rate",
    color_continuous_scale=[
        "#42658B",
        "#F59E0B",
        "#EF4444",
    ],
    labels={
        "agent_name": "AI Agent",
        "anomaly_rate": "Anomaly Rate (%)",
    },
)

fig.update_layout(height=420)
st.plotly_chart(fig, width="stretch")

st.dataframe(
    agent_risk.sort_values(
        "anomaly_rate",
        ascending=False
    ).round(4),
    width="stretch",
    hide_index=True,
)

# Anomaly incident explorer
st.divider()
st.subheader("Detected Anomalies")

st.caption(
    "Detected anomalies are statistical signals "
    "requiring investigation, not confirmed failures."
)

if anomalies.empty:
    st.info("No anomaly incidents to display.")
else:
    st.dataframe(
        anomalies.sort_values(
            "metric_date",
            ascending=False
        ).round(5),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download Anomaly Incident Report",
        data=anomalies.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="anomaly_incident_report.csv",
        mime="text/csv",
    )

# Machine learning information
st.divider()
st.subheader("Detection Method")

with st.expander(
    "How Isolation Forest detects anomalies"
):
    st.write(
        "Isolation Forest identifies unusual "
        "observations by isolating data points "
        "through random feature splits."
    )

    st.write(
        "This dashboard visualises saved "
        "anomaly detection results from "
        "the PostgreSQL machine learning table."
    )

    st.info(
        "Anomaly scores are model-specific "
        "and should not be interpreted "
        "as failure probabilities."
    )

st.caption(
    "AI-INSIGHT-360 | Anomaly Detection"
)

st.caption(
    "Developed by Murali Dheekonda"
)
