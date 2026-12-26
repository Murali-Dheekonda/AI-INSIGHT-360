
import os
import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src.ingestion.api import app
from src.db_config import connect_db


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Database integration tests require explicit opt-in",
)

client = TestClient(app)


@pytest.fixture
def payload():

    trace_id = str(uuid.uuid4())

    data = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_id": "ag-support",
        "model_id": "gpt-4o",
        "session_id": f"pytest-{trace_id}",
        "span_type": "LLM",
        "input_tokens": 850,
        "output_tokens": 320,
        "latency_ms": 1250,
        "status": "SUCCESS",
        "task_completed": True,
        "error_code": None,
    }

    yield data

    # Remove only records created by this test.
    with connect_db() as conn:
        conn.execute(
            "DELETE FROM fact_traces WHERE trace_id = %s",
            (trace_id,),
        )


def test_successful_trace_insertion(payload):

    response = client.post(
        "/v1/traces",
        json=payload,
    )

    assert response.status_code == 201

    result = response.json()

    assert result["status"] == "inserted"
    assert result["trace_id"] == payload["trace_id"]
    assert result["cost_gbp"] >= 0


def test_duplicate_trace_protection(payload):

    first = client.post("/v1/traces", json=payload)
    second = client.post("/v1/traces", json=payload)

    assert first.status_code == 201
    assert first.json()["status"] == "inserted"

    assert second.status_code in (200, 201)
    assert second.json()["status"] == "duplicate_ignored"

    with connect_db() as conn:

        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM fact_traces
            WHERE trace_id = %s
            """,
            (payload["trace_id"],),
        ).fetchone()[0]

    assert count == 1


def test_span_persistence(payload):

    response = client.post("/v1/traces", json=payload)

    assert response.status_code == 201

    with connect_db() as conn:

        row = conn.execute(
            """
            SELECT model_id, input_tokens,
                   output_tokens, latency_ms
            FROM fact_spans
            WHERE trace_id = %s
            """,
            (payload["trace_id"],),
        ).fetchone()

    assert row is not None
    assert row[0] == payload["model_id"]
    assert row[1] == payload["input_tokens"]
    assert row[2] == payload["output_tokens"]
    assert row[3] == payload["latency_ms"]


def test_unknown_model(payload):

    payload["model_id"] = "invalid-test-model"

    response = client.post("/v1/traces", json=payload)

    assert response.status_code == 400


def test_unknown_agent(payload):

    payload["agent_id"] = "invalid-test-agent"

    response = client.post("/v1/traces", json=payload)

    assert response.status_code == 400


def test_duplicate_span_protection(payload):

    first = client.post("/v1/traces", json=payload)
    second = client.post("/v1/traces", json=payload)

    assert first.status_code == 201
    assert second.json()["status"] == "duplicate_ignored"

    with connect_db() as conn:

        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM fact_spans
            WHERE trace_id = %s
            """,
            (payload["trace_id"],),
        ).fetchone()[0]

    assert count == 1
