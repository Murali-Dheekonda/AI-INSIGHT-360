import os
from datetime import timedelta
import numpy as np
import pandas as pd
import psycopg
from xgboost import XGBRegressor

DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://admin:password123@localhost:5432/ai_insight_360",
)


def main(horizon_days: int = 14) -> None:
    query = """
        SELECT trace_date::date AS metric_date, SUM(total_cost_gbp) AS daily_cost_gbp
        FROM vw_tableau_trace_overview
        GROUP BY 1
        ORDER BY 1
    """
    with psycopg.connect(DSN) as conn:
        daily = pd.read_sql(query, conn)

    daily["metric_date"] = pd.to_datetime(daily["metric_date"]).dt.date
    daily["daily_cost_gbp"] = daily["daily_cost_gbp"].astype(float)

    work = daily.copy()
    work["lag_1"] = work["daily_cost_gbp"].shift(1)
    work["lag_7"] = work["daily_cost_gbp"].shift(7)
    work["roll_7"] = work["daily_cost_gbp"].rolling(7).mean()
    work["dow"] = pd.to_datetime(work["metric_date"]).dt.dayofweek
    work = work.dropna().reset_index(drop=True)

    features = ["lag_1", "lag_7", "roll_7", "dow"]
    model = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
    model.fit(work[features], work["daily_cost_gbp"])

    history = list(daily["daily_cost_gbp"])
    last_date = daily["metric_date"].iloc[-1]
    forecasts = []

    for step in range(1, horizon_days + 1):
        f_date = last_date + timedelta(days=step)
        lag_1 = history[-1]
        lag_7 = history[-7] if len(history) >= 7 else np.mean(history)
        roll_7 = float(np.mean(history[-7:]))
        dow = pd.Timestamp(f_date).dayofweek
        X_next = pd.DataFrame([[lag_1, lag_7, roll_7, dow]], columns=features)
        pred = max(0.0, float(model.predict(X_next)[0]))
        forecasts.append((f_date, round(pred, 6), "xgboost-lag-v1"))
        history.append(pred)

    with psycopg.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ml_cost_forecasts (
                    forecast_date DATE PRIMARY KEY,
                    predicted_cost_gbp NUMERIC(12, 6) NOT NULL,
                    model_version VARCHAR(40) NOT NULL
                )
                """
            )
            cur.execute("TRUNCATE TABLE ml_cost_forecasts")
            cur.executemany(
                """
                INSERT INTO ml_cost_forecasts (forecast_date, predicted_cost_gbp, model_version)
                VALUES (%s, %s, %s)
                """,
                forecasts,
            )
        conn.commit()
    print(f"Saved {len(forecasts)}-day cost forecast starting {forecasts[0][0]}.")


if __name__ == "__main__":
    main()
