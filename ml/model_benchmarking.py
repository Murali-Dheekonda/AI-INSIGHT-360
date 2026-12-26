import os
import pandas as pd
import psycopg

from src.db_config import connect_db


def _norm_high(s: pd.Series) -> pd.Series:
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 0 else pd.Series(1.0, index=s.index)


def _norm_low(s: pd.Series) -> pd.Series:
    span = s.max() - s.min()
    return (s.max() - s) / span if span > 0 else pd.Series(1.0, index=s.index)


def main(w_quality: float = 0.45, w_latency: float = 0.25, w_cost: float = 0.30) -> None:
    query = """
        SELECT
            model_id,
            provider,
            COUNT(*) AS total_traces,
            AVG(CASE WHEN task_completed THEN 1.0 ELSE 0.0 END) AS task_success_rate,
            AVG(total_latency_ms) AS avg_latency_ms,
            AVG(total_cost_gbp) AS avg_cost_gbp,
            AVG(groundedness_score) AS avg_groundedness
        FROM vw_tableau_trace_overview
        WHERE model_id IS NOT NULL
        GROUP BY model_id, provider
    """
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            df = pd.DataFrame(
                cur.fetchall(),
                columns=[col.name for col in cur.description],
            )

    # Convert PostgreSQL Decimal values to numeric floats.
    numeric_columns = [
        "task_success_rate",
        "avg_latency_ms",
        "avg_cost_gbp",
        "avg_groundedness",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        ).astype(float)

    if df.empty:
        print("No model metrics available.")
        return

    df["quality_proxy"] = (
        0.6 * df["avg_groundedness"].fillna(0.85) + 0.4 * df["task_success_rate"]
    )
    df["q_score"] = _norm_high(df["quality_proxy"])
    df["l_score"] = _norm_low(df["avg_latency_ms"])
    df["c_score"] = _norm_low(df["avg_cost_gbp"])

    df["utility_score"] = (
        w_quality * df["q_score"] + w_latency * df["l_score"] + w_cost * df["c_score"]
    ).round(4)
    df["eligible"] = (df["task_success_rate"] >= 0.85) & (df["avg_latency_ms"] <= 4500)
    df = df.sort_values(["eligible", "utility_score"], ascending=[False, False]).reset_index(drop=True)
    df["rank_order"] = df.index + 1

    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ml_model_recommendations (
                    rank_order INT PRIMARY KEY,
                    model_id VARCHAR(50) NOT NULL,
                    provider VARCHAR(50) NOT NULL,
                    total_traces INT,
                    task_success_rate NUMERIC(6, 4),
                    avg_latency_ms NUMERIC(10, 2),
                    avg_cost_gbp NUMERIC(10, 6),
                    avg_groundedness NUMERIC(6, 4),
                    utility_score NUMERIC(6, 4),
                    eligible BOOLEAN
                )
                """
            )
            cur.execute("TRUNCATE TABLE ml_model_recommendations")
            rows = [
                (
                    int(r.rank_order),
                    r.model_id,
                    r.provider,
                    int(r.total_traces),
                    float(r.task_success_rate),
                    float(r.avg_latency_ms),
                    float(r.avg_cost_gbp),
                    float(r.avg_groundedness or 0.0),
                    float(r.utility_score),
                    bool(r.eligible),
                )
                for r in df.itertuples(index=False)
            ]
            cur.executemany(
                """
                INSERT INTO ml_model_recommendations
                    (rank_order, model_id, provider, total_traces, task_success_rate, avg_latency_ms, avg_cost_gbp, avg_groundedness, utility_score, eligible)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
        conn.commit()
    print(df[["rank_order", "model_id", "utility_score", "eligible"]].to_string(index=False))


if __name__ == "__main__":
    main()
