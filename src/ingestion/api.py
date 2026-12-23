import os
import uuid
from datetime import datetime, timezone
from typing import Literal
import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DSN = os.getenv(
    "DATABASE_URL",
    "postgresql://admin:password123@localhost:5432/ai_insight_360",
)

app = FastAPI(title="AI Insight 360 Ingestion API", version="0.1.0")


class TraceIngestRequest(BaseModel):
    agent_id: str
    model_id: str
    session_id: str | None = None
    span_type: Literal["LLM", "RETRIEVAL", "TOOL"] = "LLM"
    input_tokens: int = Field(ge=0, default=0)
    output_tokens: int = Field(ge=0, default=0)
    latency_ms: int = Field(ge=0)
    status: Literal["SUCCESS", "ERROR", "TIMEOUT"] = "SUCCESS"
    task_completed: bool = True
    error_code: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/traces", status_code=201)
def ingest_trace(payload: TraceIngestRequest) -> dict:
    trace_id = str(uuid.uuid4())
    span_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    try:
        with psycopg.connect(DSN) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT input_cost_per_1k_gbp, output_cost_per_1k_gbp FROM dim_models WHERE model_id = %s",
                    (payload.model_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=400, detail=f"Unknown model_id: {payload.model_id}")

                in_rate, out_rate = float(row[0]), float(row[1])
                cost_gbp = round(
                    (payload.input_tokens / 1000.0) * in_rate
                    + (payload.output_tokens / 1000.0) * out_rate,
                    6,
                )

                cur.execute(
                    """
                    INSERT INTO fact_traces
                        (trace_id, agent_id, session_id, start_time, total_latency_ms, status, task_completed, error_code)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        trace_id,
                        payload.agent_id,
                        payload.session_id,
                        now,
                        payload.latency_ms,
                        payload.status,
                        payload.task_completed,
                        payload.error_code,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO fact_spans
                        (span_id, trace_id, model_id, span_type, input_tokens, output_tokens, cost_gbp, latency_ms, error_code)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        span_id,
                        trace_id,
                        payload.model_id,
                        payload.span_type,
                        payload.input_tokens,
                        payload.output_tokens,
                        cost_gbp,
                        payload.latency_ms,
                        payload.error_code,
                    ),
                )
            conn.commit()
    except psycopg.Error as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"trace_id": trace_id, "span_id": span_id, "cost_gbp": cost_gbp}
