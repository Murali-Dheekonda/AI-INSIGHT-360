
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sqlalchemy import text
from src.dashboard.database import (
    get_engine,
    check_database,
    load_traces,
)

st.set_page_config(
    page_title="Cost Forecasting | AI-INSIGHT-360",
    page_icon="💰",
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

st.title("Cost Analysis & Forecasting")

st.caption(
    "Multi-model forecasting | Cost forecasting "
    "| AI financial operations | Synthetic telemetry"
)

if not check_database():
    st.error("PostgreSQL connection unavailable.")
    st.stop()

st.sidebar.success("PostgreSQL Connected")


@st.cache_data(ttl=60)
def load_forecasts():
    query = """
        SELECT
            forecast_date,
            predicted_cost_gbp,
            model_version
        FROM public.ml_cost_forecasts
        ORDER BY forecast_date
    """

    with get_engine().connect() as conn:
        conn.execute(
            text("SET TRANSACTION READ ONLY")
        )
        return pd.read_sql(text(query), conn)


if st.sidebar.button(
    "Refresh Cost Data",
    width="stretch"
):
    st.cache_data.clear()
    st.rerun()

try:
    historical = load_traces().copy()
    forecasts = load_forecasts().copy()

except Exception as exc:
    st.error(f"Unable to load cost data: {exc}")
    st.stop()

if historical.empty:
    st.warning("No historical telemetry available.")
    st.stop()

if forecasts.empty:
    st.warning(
        "No saved forecasts available. "
        "Run the cost forecasting pipeline first."
    )
    st.stop()

# Prepare historical cost data
historical["start_time"] = pd.to_datetime(
    historical["start_time"],
    utc=True,
    errors="coerce",
)

historical["total_cost_gbp"] = pd.to_numeric(
    historical["total_cost_gbp"],
    errors="coerce",
)

historical = historical.dropna(
    subset=["start_time", "total_cost_gbp"]
)

historical["date"] = (
    historical["start_time"]
    .dt.tz_convert(None)
    .dt.normalize()
)

daily = historical.groupby(
    "date",
    as_index=False
).agg(
    actual_cost=("total_cost_gbp", "sum"),
    total_traces=("trace_id", "nunique"),
)

if daily.empty:
    st.warning("No valid historical cost records.")
    st.stop()

# Prepare forecast data
forecasts["forecast_date"] = pd.to_datetime(
    forecasts["forecast_date"],
    errors="coerce",
)

forecasts["predicted_cost_gbp"] = pd.to_numeric(
    forecasts["predicted_cost_gbp"],
    errors="coerce",
)

forecasts = forecasts.dropna(
    subset=[
        "forecast_date",
        "predicted_cost_gbp"
    ]
)

if forecasts.empty:
    st.warning("No valid forecast records.")
    st.stop()

# Forecast configuration
st.sidebar.header("Forecast Configuration")

versions = sorted(
    forecasts["model_version"]
    .dropna()
    .unique()
)

if not versions:
    st.warning("No forecast model versions available.")
    st.stop()

selected_version = st.sidebar.selectbox(
    "Forecast Model Version",
    versions,
)

forecasts = forecasts[
    forecasts["model_version"] == selected_version
].sort_values("forecast_date").copy()

if forecasts["forecast_date"].duplicated().any():
    st.error(
        "Duplicate forecast dates detected "
        "for this model version."
    )
    st.stop()

if (forecasts["predicted_cost_gbp"] < 0).any():
    st.error(
        "Negative cost predictions detected. "
        "Review the forecasting pipeline."
    )
    st.stop()

forecast_days = len(forecasts)

horizon = st.sidebar.slider(
    "Forecast Horizon (Days)",
    min_value=1,
    max_value=max(2, forecast_days),
    value=forecast_days,
    disabled=forecast_days == 1,
)

forecasts = forecasts.head(horizon).copy()

# Financial KPIs
historical_cost = daily["actual_cost"].sum()

average_daily_cost = daily["actual_cost"].mean()

forecast_total = forecasts[
    "predicted_cost_gbp"
].sum()

forecast_daily_average = forecasts[
    "predicted_cost_gbp"
].mean()

st.sidebar.header("Budget Planning")

budget = st.sidebar.number_input(
    "Forecast Period Budget (£)",
    min_value=0.01,
    value=float(max(1.0, round(forecast_total * 1.2, 2))),
    step=0.50,
)

budget_remaining = budget - forecast_total

budget_utilisation = (
    forecast_total / budget * 100
)

st.subheader("Cost Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Historical AI Spend",
    f"£{historical_cost:,.2f}"
)

c2.metric(
    "Average Daily Spend",
    f"£{average_daily_cost:,.3f}"
)

c3.metric(
    "Forecasted Spend",
    f"£{forecast_total:,.2f}"
)

c4.metric(
    "Budget Remaining",
    f"£{budget_remaining:,.2f}"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Forecast Days",
    len(forecasts)
)

c6.metric(
    "Predicted Daily Cost",
    f"£{forecast_daily_average:,.3f}"
)

c7.metric(
    "Budget Utilisation",
    f"{budget_utilisation:.1f}%"
)

c8.metric(
    "Forecast Engine",
    selected_version
)

if forecast_total > budget:
    st.error(
        f"Projected budget overspend: "
        f"£{forecast_total - budget:,.2f}"
    )
else:
    st.success(
        f"Forecasted expenditure is within budget. "
        f"Remaining budget: £{budget_remaining:,.2f}"
    )

st.divider()

# Historical and predicted costs
st.subheader("Historical and Forecast Spend")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=daily["date"],
        y=daily["actual_cost"],
        mode="lines+markers",
        name="Historical Cost",
        line=dict(
            color="#42658B",
            width=3
        ),
    )
)

fig.add_trace(
    go.Scatter(
        x=forecasts["forecast_date"],
        y=forecasts["predicted_cost_gbp"],
        mode="lines+markers",
        name="Predicted Cost",
        line=dict(
            color="#39805B",
            width=3,
            dash="dash"
        ),
    )
)

fig.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title="Date",
    yaxis_title="Daily AI Cost (£)",
    hovermode="x unified",
)

st.plotly_chart(fig, width="stretch")

if (
    forecasts["forecast_date"].min()
    <= daily["date"].max()
):
    st.warning(
        "Stored forecast dates overlap historical data. "
        "The predictions may be stale or represent "
        "a previous forecasting period."
    )

# Cumulative cost and budget
st.subheader("Budget Forecast")

forecasts["cumulative_cost"] = forecasts[
    "predicted_cost_gbp"
].cumsum()

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=forecasts["forecast_date"],
        y=forecasts["cumulative_cost"],
        mode="lines+markers",
        name="Cumulative Forecast",
        fill="tozeroy",
        line=dict(
            color="#42658B",
            width=3
        ),
    )
)

fig.add_hline(
    y=budget,
    line_dash="dash",
    line_color="#EF4444",
    annotation_text="Budget Limit",
)

fig.update_layout(
    template="plotly_white",
    height=400,
    xaxis_title="Forecast Date",
    yaxis_title="Cumulative Cost (£)",
)

st.plotly_chart(fig, width="stretch")

# Cost attribution
st.divider()
st.subheader("Cost Breakdown")

provider_cost = historical.groupby(
    "provider",
    as_index=False
).agg(
    total_cost=("total_cost_gbp", "sum")
)

model_cost = historical.groupby(
    "model_id",
    as_index=False
).agg(
    total_cost=("total_cost_gbp", "sum")
)

left, right = st.columns(2)

with left:
    fig = px.pie(
        provider_cost,
        names="provider",
        values="total_cost",
        hole=0.65,
        title="Historical Cost by Provider",
        template="plotly_white",
    )

    fig.update_layout(height=380)

    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.bar(
        model_cost.sort_values("total_cost"),
        x="total_cost",
        y="model_id",
        orientation="h",
        title="Historical Cost by AI Model",
        template="plotly_white",
        color_discrete_sequence=["#7776A8"],
        labels={
            "total_cost": "Total Cost (£)",
            "model_id": "AI Model",
        },
    )

    fig.update_layout(height=380)

    st.plotly_chart(fig, width="stretch")

# Scenario planning
st.divider()
st.subheader("Cost Scenarios")

st.caption(
    "Estimate the financial impact of changing "
    "AI workload volumes."
)

growth = st.slider(
    "Expected Workload Change (%)",
    min_value=-50,
    max_value=200,
    value=20,
    step=5,
)

scenario_cost = forecast_total * (
    1 + growth / 100
)

scenario_difference = scenario_cost - forecast_total

c1, c2, c3 = st.columns(3)

c1.metric(
    "Baseline Forecast",
    f"£{forecast_total:,.2f}"
)

c2.metric(
    "Scenario Forecast",
    f"£{scenario_cost:,.2f}"
)

c3.metric(
    "Additional Cost",
    f"£{scenario_difference:,.2f}"
)

st.caption(
    "Scenario estimates assume a proportional "
    "relationship between workload and cost. "
    "They are not newly generated model predictions."
)

# Forecast report
st.divider()
st.subheader("Daily Forecast")

st.dataframe(
    forecasts.round({"predicted_cost_gbp": 5}),
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download Cost Forecast Report",
    data=forecasts.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="ai_cost_forecast_report.csv",
    mime="text/csv",
)

# Model documentation
with st.expander("Forecasting Methodology"):
    st.write(
        "XGBoost is one candidate in the gradient-boosting and baseline comparison. The original description refers to decision "
        "tree algorithm used for predictive modelling."
    )

    st.write(
        "This dashboard reads existing forecast "
        "outputs from the PostgreSQL "
        "ml_cost_forecasts table."
    )

    st.info(
        "Forecast accuracy requires separate "
        "backtesting and validation. "
        "Predicted expenditure is not guaranteed."
    )

st.caption(
    "AI-INSIGHT-360 | Cost Forecasting"
)

st.caption(
    "Developed by Murali Dheekonda"
)
