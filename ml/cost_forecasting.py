
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.db_config import connect_db


FEATURES = ["lag_1", "lag_7", "roll_7", "dow"]

MODELS = [
    "naive-v3",
    "moving-average-v3",
    "seasonal-naive-v3",
    "xgboost-lag-v3",
]


def build_model():
    return XGBRegressor(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.08,
        random_state=42,
        n_jobs=2,
        objective="reg:squarederror",
    )


def prepare_features(daily):

    work = daily.copy()

    work["lag_1"] = work["daily_cost_gbp"].shift(1)
    work["lag_7"] = work["daily_cost_gbp"].shift(7)

    work["roll_7"] = (
        work["daily_cost_gbp"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    work["dow"] = work["metric_date"].dt.day_of_week

    return work.dropna().reset_index(drop=True)


def fit_xgboost(daily):

    work = prepare_features(daily)

    model = build_model()

    model.fit(
        work[FEATURES],
        work["daily_cost_gbp"],
    )

    return model


def recursive_forecast(
    model_name,
    history,
    last_date,
    horizon,
    model=None,
):

    history = list(history)
    predictions = []

    if model_name not in MODELS:
        raise ValueError("Unknown forecasting model")

    if len(history) < 7:
        raise ValueError("At least seven historical days required")

    if horizon < 1:
        raise ValueError("Forecast horizon must be positive")

    for step in range(1, horizon + 1):

        forecast_date = last_date + timedelta(days=step)

        if model_name == "naive-v3":

            prediction = history[-1]

        elif model_name == "moving-average-v3":

            prediction = np.mean(history[-7:])

        elif model_name == "seasonal-naive-v3":

            prediction = history[-7]

        else:

            if model is None:
                raise ValueError("XGBoost model is required")

            features = pd.DataFrame(
                [[
                    history[-1],
                    history[-7],
                    float(np.mean(history[-7:])),
                    pd.Timestamp(forecast_date).day_of_week,
                ]],
                columns=FEATURES,
            )

            prediction = model.predict(features)[0]

        prediction = float(prediction)

        if not np.isfinite(prediction):
            raise ValueError("Invalid forecast generated")

        prediction = max(0.0, prediction)

        predictions.append(prediction)
        history.append(prediction)

    return predictions


def evaluate_models(daily, horizon_days=14):

    # Preserve at least 14 calendar days for initial training.
    validation_horizon = min(
        horizon_days,
        len(daily) - 14,
    )

    if validation_horizon < 1:
        raise ValueError("Insufficient validation history")

    final_origin = len(daily) - validation_horizon

    origins = list(
        range(14, final_origin + 1, 7)
    )

    if origins[-1] != final_origin:
        origins.append(final_origin)

    actual_values = []

    predictions = {
        name: [] for name in MODELS
    }

    for origin in origins:

        train = daily.iloc[:origin].copy()

        test = daily.iloc[
            origin:origin + validation_horizon
        ]

        history = train["daily_cost_gbp"].tolist()

        last_date = train["metric_date"].iloc[-1].date()

        actual_values.extend(
            test["daily_cost_gbp"].tolist()
        )

        xgb_model = fit_xgboost(train)

        for name in MODELS:

            predicted = recursive_forecast(
                model_name=name,
                history=history,
                last_date=last_date,
                horizon=len(test),
                model=xgb_model,
            )

            predictions[name].extend(predicted)

    results = []

    for name in MODELS:

        mae = mean_absolute_error(
            actual_values,
            predictions[name],
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_values,
                predictions[name],
            )
        )

        results.append({
            "model_version": name,
            "mae": float(mae),
            "rmse": float(rmse),
        })

    results.sort(
        key=lambda row: (
            row["mae"],
            row["rmse"],
        )
    )

    return results, validation_horizon, len(origins)


def main(horizon_days: int = 14):

    if horizon_days < 1:
        raise ValueError("Forecast horizon must be positive")

    query = """
        SELECT
            trace_date::date AS metric_date,
            SUM(total_cost_gbp) AS daily_cost_gbp
        FROM vw_tableau_trace_overview
        GROUP BY 1
        ORDER BY 1
    """

    with connect_db() as conn:
        records = conn.execute(query).fetchall()

    daily = pd.DataFrame(
        records,
        columns=["metric_date", "daily_cost_gbp"],
    )

    if daily.empty:
        raise ValueError("No historical cost data available")

    daily["metric_date"] = pd.to_datetime(
        daily["metric_date"]
    )

    daily["daily_cost_gbp"] = (
        daily["daily_cost_gbp"].astype(float)
    )

    daily = daily.sort_values(
        "metric_date"
    ).reset_index(drop=True)

    if len(daily) < 21:
        raise ValueError(
            "At least 21 observed historical days are required"
        )

    if not np.isfinite(daily["daily_cost_gbp"]).all():
        raise ValueError("Invalid historical cost values")

    if (daily["daily_cost_gbp"] < 0).any():
        raise ValueError("Negative historical costs detected")

    observed_days = len(daily)

    full_dates = pd.date_range(
        start=daily["metric_date"].min(),
        end=daily["metric_date"].max(),
        freq="D",
    )

    missing_days = len(full_dates) - observed_days

    # Demo assumption: missing dates represent zero recorded cost.
    daily = (
        daily.set_index("metric_date")
        .reindex(full_dates, fill_value=0.0)
        .rename_axis("metric_date")
        .reset_index()
    )

    results, validation_horizon, validation_windows = (
        evaluate_models(daily, horizon_days)
    )

    winner = results[0]

    selected_model = winner["model_version"]

    baseline = next(
        row for row in results
        if row["model_version"] == "naive-v3"
    )

    print("=" * 65)
    print("AI-INSIGHT-360 COST FORECASTING")
    print("=" * 65)

    print(f"Observed historical days: {observed_days}")
    print(f"Missing calendar days: {missing_days}")
    print(f"Total calendar days: {len(daily)}")
    print(f"Validation horizon: {validation_horizon} days")
    print(f"Validation windows: {validation_windows}")

    print("\nMODEL PERFORMANCE COMPARISON")

    print(
        pd.DataFrame(results).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print(f"\nSelected model: {selected_model}")

    if baseline["mae"] > 0:

        improvement = (
            (baseline["mae"] - winner["mae"])
            / baseline["mae"]
        ) * 100

        print(
            f"Validation improvement vs naive: "
            f"{improvement:.2f}%"
        )

    model = None

    if selected_model == "xgboost-lag-v3":
        model = fit_xgboost(daily)

    history = daily["daily_cost_gbp"].tolist()

    last_date = daily["metric_date"].iloc[-1].date()

    predictions = recursive_forecast(
        model_name=selected_model,
        history=history,
        last_date=last_date,
        horizon=horizon_days,
        model=model,
    )

    forecasts = [
        (
            last_date + timedelta(days=i + 1),
            round(prediction, 6),
            selected_model,
        )
        for i, prediction in enumerate(predictions)
    ]

    with connect_db() as conn:

        with conn.cursor() as cur:

            cur.execute(
                "TRUNCATE TABLE ml_cost_forecasts"
            )

            cur.executemany(
                """
                INSERT INTO ml_cost_forecasts (
                    forecast_date,
                    predicted_cost_gbp,
                    model_version
                )
                VALUES (%s, %s, %s)
                """,
                forecasts,
            )

            cur.execute(
                "SELECT COUNT(*) FROM ml_cost_forecasts"
            )

            saved_rows = cur.fetchone()[0]

            if saved_rows != horizon_days:
                raise RuntimeError(
                    "Forecast output validation failed"
                )

    print("\n" + "=" * 65)
    print("FORECAST GENERATION SUCCESSFUL")
    print("=" * 65)

    print(f"Selected model: {selected_model}")
    print(f"Forecast horizon: {horizon_days} days")
    print(f"Forecast start: {forecasts[0][0]}")
    print(f"Forecast end: {forecasts[-1][0]}")

    print(
        f"Total predicted cost: GBP "
        f"{sum(row[1] for row in forecasts):.6f}"
    )

    print(f"Database rows saved: {saved_rows}")
    print("=" * 65)

    return {
        "model_version": selected_model,
        "mae": winner["mae"],
        "rmse": winner["rmse"],
        "baseline_mae": baseline["mae"],
        "observed_days": observed_days,
        "missing_days": missing_days,
        "forecast_days": horizon_days,
        "saved_rows": saved_rows,
        "validation_horizon": validation_horizon,
        "validation_windows": validation_windows,
        "model_comparison": results,
    }


if __name__ == "__main__":
    main()
