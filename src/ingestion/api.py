
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

app = FastAPI(
    title="AI Insight 360 Ingestion API",
    version="2.0.0",
)


def connect_db():
    return psycopg.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "ai_insight_360"),
        user=os.getenv("DB_USER", "admin"),
        password=os.environ["DB_PASSWORD"],
        connect_timeout=5,
    )


class TraceIngestRequest(BaseModel):
    trace_id: uuid.UUID | None = None
    timestamp: datetime | None = None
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
def health():
    try:
        with connect_db() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "database": "connected"}
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Database unavailable",
        )


@app.post("/v1/traces", status_code=201)
def ingest_trace(payload: TraceIngestRequest):
    trace_id = str(payload.trace_id or uuid.uuid4())
    span_id = str(uuid.uuid4())
    now = payload.timestamp or datetime.now(timezone.utc)

    try:
        with connect_db() as conn:
            with conn.cursor() as cur:

                cur.execute(
                    """
                    SELECT input_cost_per_1k_gbp,
                           output_cost_per_1k_gbp
                    FROM dim_models
                    WHERE model_id = %s
                    """,
                    (payload.model_id,),
                )

                row = cur.fetchone()

                if not row:
                    raise HTTPException(
                        status_code=400,
                        detail="Unknown model_id",
                    )

                cur.execute(
                    "SELECT 1 FROM dim_agents WHERE agent_id = %s",
                    (payload.agent_id,),
                )

                if not cur.fetchone():
                    raise HTTPException(
                        status_code=400,
                        detail="Unknown agent_id",
                    )

                cost_gbp = round(
                    payload.input_tokens / 1000 * float(row[0])
                    + payload.output_tokens / 1000 * float(row[1]),
                    6,
                )

                cur.execute(
                    """
                    INSERT INTO fact_traces (
                        trace_id, agent_id, session_id,
                        start_time, total_latency_ms,
                        status, task_completed, error_code
                    )
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (trace_id) DO NOTHING
                    RETURNING trace_id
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

                if cur.fetchone() is None:
                    return {
                        "trace_id": trace_id,
                        "status": "duplicate_ignored",
                    }

                cur.execute(
                    """
                    INSERT INTO fact_spans (
                        span_id, trace_id, model_id,
                        span_type, input_tokens,
                        output_tokens, cost_gbp,
                        latency_ms, error_code
                    )
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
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

    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Database ingestion failed",
        )

    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "cost_gbp": cost_gbp,
        "status": "inserted",
    }
