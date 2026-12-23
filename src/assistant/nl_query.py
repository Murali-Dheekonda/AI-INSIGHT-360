import os
import psycopg
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

def get_db_snapshot() -> str:
    db_url = os.getenv("DATABASE_URL")
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT model_id, provider, total_traces, task_success_rate,
                       avg_latency_ms, avg_cost_gbp, utility_score, rank_order
                FROM ml_model_recommendations
                ORDER BY rank_order;
            """)
            recs = cur.fetchall()

            cur.execute("""
                SELECT COUNT(*), COUNT(*) FILTER (WHERE is_anomaly = true)
                FROM ml_daily_anomalies;
            """)
            total_days, anomalies = cur.fetchone()

            cur.execute("""
                SELECT MIN(forecast_date), MAX(forecast_date), ROUND(SUM(predicted_cost_gbp)::numeric, 2)
                FROM ml_cost_forecasts;
            """)
            f_start, f_end, f_total = cur.fetchone()

    return (
        "Model Recommendations (rank, model, provider, traces, success_rate, avg_latency_ms, avg_cost_gbp, utility):\n"
        + "\n".join(str(r) for r in recs)
        + f"\n\nAnomalies: {anomalies} flagged out of {total_days} evaluated rows."
        + f"\n14-Day Cost Forecast ({f_start} to {f_end}): £{f_total} total predicted spend."
    )

def ask_assistant(question: str) -> str:
    context = get_db_snapshot()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the AI Insight 360 analytics assistant. Answer the user's question "
                    "concisely and accurately using ONLY the database snapshot below.\n\n"
                    f"DATABASE SNAPSHOT:\n{context}"
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content
