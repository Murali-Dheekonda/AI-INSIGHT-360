import os
import random
import uuid
from datetime import datetime, timedelta, timezone
import psycopg

DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://admin:password123@localhost:5432/ai_insight_360",
)

AGENTS = [
    ("ag-support", "Customer Support Copilot", "Customer Support", "CX Platform", 2200),
    ("ag-rag-docs", "Internal Policy RAG Agent", "RAG", "Knowledge Ops", 2600),
    ("ag-finance", "Financial Variance Analyst", "Finance", "FP&A", 3500),
    ("ag-reports", "Executive Brief Generator", "Reporting", "Strategy", 4000),
]

MODELS = [
    ("gpt-4o-mini", "OpenAI", 0.00012, 0.00048, 128000),
    ("gpt-4o", "OpenAI", 0.00200, 0.00800, 128000),
    ("claude-sonnet", "Anthropic", 0.00240, 0.01200, 200000),
    ("gemini-flash", "Google", 0.00010, 0.00040, 1000000),
]


def main(num_traces: int = 3000, days: int = 30, seed: int = 42) -> None:
    rng = random.Random(seed)
    now = datetime.now(timezone.utc)
    start_window = now - timedelta(days=days)

    with psycopg.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO dim_agents (agent_id, agent_name, domain, owner_team, sla_latency_ms)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (agent_id) DO NOTHING
                """,
                AGENTS,
            )
            cur.executemany(
                """
                INSERT INTO dim_models (model_id, provider, input_cost_per_1k_gbp, output_cost_per_1k_gbp, max_context_tokens)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (model_id) DO NOTHING
                """,
                MODELS,
            )

            model_costs = {m[0]: (m[2], m[3]) for m in MODELS}
            traces, spans, evals = [], [], []

            for _ in range(num_traces):
                age_days = rng.uniform(0, days)
                ts = start_window + timedelta(days=age_days)
                days_from_end = days - age_days

                agent_id, _, _, _, sla_ms = rng.choice(AGENTS)
                model_id = rng.choices(
                    [m[0] for m in MODELS],
                    weights=[0.35, 0.25, 0.20, 0.20],
                    k=1,
                )[0]

                in_spike = days_from_end <= 5 and agent_id in ("ag-finance", "ag-rag-docs")
                roll = rng.random()
                if roll < 0.03 or (in_spike and roll < 0.09):
                    status, completed, err = "TIMEOUT", False, "ERR_UPSTREAM_TIMEOUT"
                    latency_ms = rng.randint(sla_ms + 1500, sla_ms + 6000)
                elif roll < 0.07:
                    status, completed, err = "ERROR", False, "ERR_RATE_LIMIT_429"
                    latency_ms = rng.randint(400, 1800)
                else:
                    status, completed, err = "SUCCESS", True, None
                    base = rng.randint(650, int(sla_ms * 0.95))
                    latency_ms = int(base * (1.45 if in_spike else 1.0))

                trace_id = str(uuid.uuid4())
                session_id = f"sess-{rng.randint(1000, 9999)}"
                traces.append(
                    (trace_id, agent_id, session_id, ts, latency_ms, status, completed, err)
                )

                in_tok = rng.randint(400, 2200) * (3 if in_spike else 1)
                out_tok = rng.randint(150, 900) * (2 if in_spike else 1)
                in_rate, out_rate = model_costs[model_id]
                cost_gbp = round((in_tok / 1000.0) * in_rate + (out_tok / 1000.0) * out_rate, 6)

                spans.append(
                    (
                        str(uuid.uuid4()),
                        trace_id,
                        model_id,
                        "LLM",
                        in_tok,
                        out_tok,
                        cost_gbp,
                        latency_ms,
                        err,
                    )
                )

                if status != "SUCCESS" or rng.random() < 0.35:
                    drift = 0.14 if (days_from_end <= 7 and agent_id == "ag-rag-docs") else 0.0
                    grounded = max(0.25, min(0.99, rng.gauss(0.90 - drift, 0.07)))
                    relevance = max(0.30, min(0.99, rng.gauss(0.91 - drift * 0.5, 0.06)))
                    recall = max(0.25, min(0.99, rng.gauss(0.88 - drift * 0.8, 0.08)))
                    hallucinated = grounded < 0.72
                    evals.append(
                        (
                            str(uuid.uuid4()),
                            trace_id,
                            "synth-judge-v1",
                            round(grounded, 4),
                            round(relevance, 4),
                            round(recall, 4),
                            hallucinated,
                            ts + timedelta(seconds=2),
                        )
                    )

            cur.executemany(
                """
                INSERT INTO fact_traces
                    (trace_id, agent_id, session_id, start_time, total_latency_ms, status, task_completed, error_code)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                traces,
            )
            cur.executemany(
                """
                INSERT INTO fact_spans
                    (span_id, trace_id, model_id, span_type, input_tokens, output_tokens, cost_gbp, latency_ms, error_code)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                spans,
            )
            cur.executemany(
                """
                INSERT INTO fact_evaluations
                    (eval_id, trace_id, evaluator_version, groundedness_score, relevance_score, context_recall, hallucination_flag, evaluated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                evals,
            )

        conn.commit()
    print(f"Inserted {len(traces)} traces, {len(spans)} spans, and {len(evals)} evaluations.")


if __name__ == "__main__":
    main()
