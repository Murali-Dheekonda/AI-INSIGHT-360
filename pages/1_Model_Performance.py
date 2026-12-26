
import pandas as pd
import plotly.express as px
import streamlit as st

from sqlalchemy import text
from src.dashboard.database import (
    load_traces,
    check_database,
    get_engine,
)

st.set_page_config(
    page_title="Model Performance | AI-INSIGHT-360",
    page_icon="🧠",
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

st.title("Model Performance")
st.caption(
    "Model benchmarking, operational efficiency "
    "and AI quality intelligence | Synthetic telemetry"
)

if not check_database():
    st.error("PostgreSQL connection unavailable.")
    st.stop()

st.sidebar.success("PostgreSQL Connected")

try:
    df = load_traces().copy()
except Exception as exc:
    st.error(f"Unable to load telemetry: {exc}")
    st.stop()

if df.empty:
    st.warning("No telemetry records available.")
    st.stop()

# Data preparation
numeric_columns = [
    "total_latency_ms",
    "total_cost_gbp",
    "groundedness_score",
    "relevance_score",
    "total_input_tokens",
    "total_output_tokens",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True, errors="coerce"
)

df["date"] = df["start_time"].dt.date

# Filters
st.sidebar.header("Performance Filters")

providers = sorted(df["provider"].dropna().unique())
models = sorted(df["model_id"].dropna().unique())

selected_providers = st.sidebar.multiselect(
    "Provider",
    providers,
    default=list(providers),
)

selected_models = st.sidebar.multiselect(
    "AI Model",
    models,
    default=list(models),
)

df = df[
    df["provider"].isin(selected_providers)
    & df["model_id"].isin(selected_models)
].copy()

if df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# Model performance aggregation
stats = df.groupby(
    ["model_id", "provider"],
    as_index=False
).agg(
    total_traces=("trace_id", "nunique"),
    avg_latency=("total_latency_ms", "mean"),
    p95_latency=(
        "total_latency_ms",
        lambda x: x.quantile(0.95)
    ),
    total_cost=("total_cost_gbp", "sum"),
    avg_cost=("total_cost_gbp", "mean"),
    success_rate=("task_completed", "mean"),
    groundedness=("groundedness_score", "mean"),
    relevance=("relevance_score", "mean"),
    hallucination_rate=("hallucination_flag", "mean"),
)

stats["success_rate"] *= 100
stats["hallucination_rate"] *= 100

stats["cost_per_1000_traces"] = (
    stats["avg_cost"] * 1000
)


def best_model(column, ascending=True):
    ranked = stats.dropna(subset=[column]).sort_values(
        column, ascending=ascending
    )
    if ranked.empty:
        return None
    return ranked.iloc[0]


fastest = best_model("avg_latency")
cheapest = best_model("avg_cost")
most_reliable = best_model("success_rate", False)
best_quality = best_model("groundedness", False)

# Executive model KPIs
st.subheader("Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Fastest Model",
    fastest["model_id"] if fastest is not None else "N/A",
    f'{fastest["avg_latency"]:,.0f} ms'
    if fastest is not None else None,
    delta_color="off",
)

c2.metric(
    "Lowest Cost Model",
    cheapest["model_id"] if cheapest is not None else "N/A",
    f'£{cheapest["avg_cost"]:.5f} / trace'
    if cheapest is not None else None,
    delta_color="off",
)

c3.metric(
    "Highest Task Success",
    most_reliable["model_id"]
    if most_reliable is not None else "N/A",
    f'{most_reliable["success_rate"]:.2f}%'
    if most_reliable is not None else None,
    delta_color="off",
)

c4.metric(
    "Highest Groundedness",
    best_quality["model_id"]
    if best_quality is not None else "N/A",
    f'{best_quality["groundedness"]:.3f}'
    if best_quality is not None else None,
    delta_color="off",
)

st.divider()

# Performance comparison charts
st.subheader("Model Performance Comparison")

left, right = st.columns(2)

with left:
    fig = px.bar(
        stats,
        x="model_id",
        y=["avg_latency", "p95_latency"],
        barmode="group",
        title="Average vs P95 Latency",
        template="plotly_white",
        color_discrete_sequence=[
            "#42658B", "#7776A8"
        ],
        labels={
            "model_id": "AI Model",
            "value": "Latency (ms)",
            "variable": "Metric",
        },
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.bar(
        stats,
        x="model_id",
        y="cost_per_1000_traces",
        color="provider",
        title="Cost per 1,000 AI Traces",
        template="plotly_white",
        labels={
            "model_id": "AI Model",
            "cost_per_1000_traces": "Cost (£)",
        },
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)

with left:
    fig = px.bar(
        stats,
        x="model_id",
        y="success_rate",
        color="provider",
        title="Task Success Rate by Model",
        template="plotly_white",
        labels={
            "model_id": "AI Model",
            "success_rate": "Success Rate (%)",
        },
    )
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.bar(
        stats,
        x="model_id",
        y="hallucination_rate",
        color="provider",
        title="Hallucination Rate by Model",
        template="plotly_white",
        labels={
            "model_id": "AI Model",
            "hallucination_rate": "Hallucination (%)",
        },
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

# Quality and cost trade-off
st.divider()
st.subheader("Cost vs Quality")

fig = px.scatter(
    stats,
    x="avg_cost",
    y="groundedness",
    size="total_traces",
    color="provider",
    text="model_id",
    hover_data=[
        "success_rate",
        "avg_latency",
        "hallucination_rate",
    ],
    title="AI Model Cost–Quality Trade-off",
    template="plotly_white",
    labels={
        "avg_cost": "Average Cost per Trace (£)",
        "groundedness": "Groundedness Score",
    },
)

fig.update_traces(textposition="top center")
fig.update_layout(height=450)

st.plotly_chart(fig, width="stretch")

# Latency distribution
st.subheader("Latency Distribution")

fig = px.box(
    df,
    x="model_id",
    y="total_latency_ms",
    color="provider",
    title="Latency Variability and Outliers",
    template="plotly_white",
    labels={
        "model_id": "AI Model",
        "total_latency_ms": "Latency (ms)",
    },
)

fig.update_layout(height=400)
st.plotly_chart(fig, width="stretch")

# Existing model benchmarking pipeline
st.divider()
st.subheader("Model Recommendations")

try:
    with get_engine().connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))

        recommendations = pd.read_sql(
            text("""
                SELECT *
                FROM public.ml_model_recommendations
                ORDER BY rank_order
            """),
            conn,
        )

    if recommendations.empty:
        st.info("No saved benchmarking results available.")
    else:
        st.caption(
            "Stored results from the model benchmarking "
            "pipeline. These rankings are independent "
            "of the current page filters."
        )

        st.dataframe(
            recommendations,
            width="stretch",
            hide_index=True,
        )

except Exception:
    st.warning(
        "Saved model recommendations are unavailable."
    )

# Detailed model performance table
st.divider()
st.subheader("Model Performance Scorecard")

st.dataframe(
    stats.round(5),
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download Model Performance Report",
    data=stats.to_csv(index=False).encode("utf-8"),
    file_name="model_performance_report.csv",
    mime="text/csv",
)

st.divider()

st.caption(
    "AI-INSIGHT-360 | Model Performance"
)

st.caption(
    "Developed by Murali Dheekonda"
)
