
import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.database import load_traces, check_database

st.set_page_config(
    page_title="AI-INSIGHT-360",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dashboard styling
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E4E0;
    padding: 16px;
    border-radius: 8px;
}
[data-testid="stMetricValue"] {
    color: #243247;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("AI-INSIGHT-360")
st.sidebar.caption("Monitoring and analytics")

if check_database():
    st.sidebar.success("Database connected")
else:
    st.sidebar.error("Database unavailable")
    st.stop()

if st.sidebar.button("Refresh data", width="stretch"):
    st.cache_data.clear()
    st.rerun()

# Header
st.title("AI-INSIGHT-360")
st.subheader("AI Agent Monitoring")
st.caption(
    "Monitor agent usage, latency, cost "
    "and reliability using synthetic telemetry."
)

# Load PostgreSQL data
try:
    df = load_traces()
except Exception as exc:
    st.error(f"Unable to load database records: {exc}")
    st.stop()

if df.empty:
    st.warning("No telemetry records available.")
    st.stop()

df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True, errors="coerce"
)

df = df.dropna(subset=["start_time"])
df["date"] = df["start_time"].dt.date

if df.empty:
    st.warning("No valid telemetry timestamps.")
    st.stop()

numeric_columns = [
    "total_latency_ms",
    "total_cost_gbp",
    "total_input_tokens",
    "total_output_tokens",
    "groundedness_score",
    "relevance_score",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Filter telemetry
st.sidebar.divider()
st.sidebar.header("Filters")

providers = sorted(df["provider"].dropna().unique())
models = sorted(df["model_id"].dropna().unique())
agents = sorted(df["agent_name"].dropna().unique())

selected_providers = st.sidebar.multiselect(
    "Provider", providers, default=list(providers)
)

selected_models = st.sidebar.multiselect(
    "AI Model", models, default=list(models)
)

selected_agents = st.sidebar.multiselect(
    "AI Agent", agents, default=list(agents)
)

date_range = st.sidebar.date_input(
    "Date Range",
    value=(df["date"].min(), df["date"].max()),
    min_value=df["date"].min(),
    max_value=df["date"].max(),
)

if len(date_range) != 2:
    st.info("Select a start date and end date.")
    st.stop()

start_date, end_date = date_range

df = df[
    df["provider"].isin(selected_providers)
    & df["model_id"].isin(selected_models)
    & df["agent_name"].isin(selected_agents)
    & (df["date"] >= start_date)
    & (df["date"] <= end_date)
].copy()

if df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# Calculate summary metrics
total_traces = df["trace_id"].nunique()
total_models = df["model_id"].nunique()
total_cost = df["total_cost_gbp"].sum(min_count=1)
avg_latency = df["total_latency_ms"].mean()

success_rate = (
    df["task_completed"].dropna().mean() * 100
)

sla_compliance = (
    1 - df["sla_breached"].dropna().mean()
) * 100

hallucination_rate = (
    df["hallucination_flag"].dropna().mean() * 100
)

groundedness = df["groundedness_score"].mean()


def format_metric(value, spec=".2f", prefix="", suffix=""):
    if pd.isna(value):
        return "N/A"
    return f"{prefix}{value:{spec}}{suffix}"


# Summary metrics
st.markdown("### Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Traces", f"{total_traces:,}")
c2.metric("Models Used", total_models)
c3.metric(
    "Total Cost",
    format_metric(total_cost, prefix="£")
)
c4.metric(
    "Average Latency",
    format_metric(avg_latency, ",.0f", suffix=" ms")
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Task Success Rate",
    format_metric(success_rate, suffix="%")
)
c6.metric(
    "SLA Compliance",
    format_metric(sla_compliance, suffix="%")
)
c7.metric(
    "Hallucination Rate",
    format_metric(hallucination_rate, suffix="%")
)
c8.metric(
    "Groundedness Score",
    format_metric(groundedness, ".3f")
)

st.divider()

# Daily telemetry aggregation
daily = df.groupby("date", as_index=False).agg(
    traces=("trace_id", "nunique"),
    cost=("total_cost_gbp", "sum"),
    latency=("total_latency_ms", "mean"),
)

model_stats = df.groupby(
    "model_id", as_index=False
).agg(
    traces=("trace_id", "nunique"),
    avg_latency=("total_latency_ms", "mean"),
    total_cost=("total_cost_gbp", "sum"),
)

st.markdown("### Usage and Performance")

left, right = st.columns(2)

with left:
    fig = px.area(
        daily,
        x="date",
        y="traces",
        title="Daily Trace Volume",
        template="plotly_white",
        color_discrete_sequence=["#42658B"],
        labels={"date": "Date", "traces": "AI Traces"},
    )
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.line(
        daily,
        x="date",
        y="cost",
        title="Daily Spend",
        markers=True,
        template="plotly_white",
        color_discrete_sequence=["#39805B"],
        labels={"date": "Date", "cost": "Cost (£)"},
    )
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)

with left:
    fig = px.pie(
        model_stats,
        names="model_id",
        values="traces",
        hole=0.65,
        title="Requests by Model",
        template="plotly_white",
    )
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.bar(
        model_stats.sort_values("avg_latency"),
        x="avg_latency",
        y="model_id",
        orientation="h",
        title="Average Latency by Model",
        template="plotly_white",
        color_discrete_sequence=["#7776A8"],
        labels={
            "avg_latency": "Average Latency (ms)",
            "model_id": "Model",
        },
    )
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

# Trace explorer
st.divider()
st.markdown("### Trace Explorer")

display_columns = [
    "trace_id",
    "start_time",
    "agent_name",
    "model_id",
    "provider",
    "status",
    "total_latency_ms",
    "total_cost_gbp",
    "task_completed",
    "groundedness_score",
    "hallucination_flag",
]

st.dataframe(
    df[display_columns].sort_values(
        "start_time", ascending=False
    ),
    width="stretch",
    hide_index=True,
)

st.download_button(
    label="Export CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="ai_insight_360_telemetry.csv",
    mime="text/csv",
)

st.divider()

st.caption(
    "AI-INSIGHT-360 | AI Agent Monitoring "
    "and Analytics"
)

st.caption(
    "Developed by Murali Dheekonda"
)
