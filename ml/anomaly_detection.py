import os
import pandas as pd
import psycopg
from sklearn.ensemble import IsolationForest

from src.db_config import connect_db


def main() -> None:
    query = """
        SELECT
            trace_date::date AS metric_date,
            agent_name,
            COUNT(*) AS trace_count,
            AVG(total_latency_ms) AS avg_latency_ms,
            SUM(total_cost_gbp) AS total_cost_gbp,
            AVG(CASE WHEN status != 'SUCCESS' THEN 1.0 ELSE 0.0 END) AS error_rate
        FROM vw_tableau_trace_overview
        GROUP BY 1, 2
        ORDER BY 1, 2
    """
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            df = pd.DataFrame(
                cur.fetchall(),
                columns=[col.name for col in cur.description],
            )

    if len(df) < 10:
        print("Not enough daily rows for anomaly detection.")
        return

    features = ["trace_count", "avg_latency_ms", "total_cost_gbp", "error_rate"]
    model = IsolationForest(contamination=0.08, random_state=42)
    preds = model.fit_predict(df[features].fillna(0))
    scores = model.decision_function(df[features].fillna(0))

    df["is_anomaly"] = preds == -1
    df["anomaly_score"] = scores.round(4)

    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ml_daily_anomalies (
                    metric_date DATE NOT NULL,
                    agent_name VARCHAR(100) NOT NULL,
                    trace_count INT,
                    avg_latency_ms NUMERIC(12, 2),
                    total_cost_gbp NUMERIC(12, 6),
                    error_rate NUMERIC(6, 4),
                    is_anomaly BOOLEAN,
                    anomaly_score NUMERIC(8, 4),
                    PRIMARY KEY (metric_date, agent_name)
                )
                """
            )
            cur.execute("TRUNCATE TABLE ml_daily_anomalies")
            rows = [
                (
                    r.metric_date,
                    r.agent_name,
                    int(r.trace_count),
                    float(r.avg_latency_ms),
                    float(r.total_cost_gbp),
                    float(r.error_rate),
                    bool(r.is_anomaly),
                    float(r.anomaly_score),
                )
                for r in df.itertuples(index=False)
            ]
            cur.executemany(
                """
                INSERT INTO ml_daily_anomalies
                    (metric_date, agent_name, trace_count, avg_latency_ms, total_cost_gbp, error_rate, is_anomaly, anomaly_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
        conn.commit()
    print(f"Saved {len(rows)} anomaly rows ({int(df['is_anomaly'].sum())} flagged).")


if __name__ == "__main__":
    main()
