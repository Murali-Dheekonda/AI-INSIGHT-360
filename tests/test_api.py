
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.ingestion import api


client = TestClient(api.app)


@pytest.fixture
def valid_payload():
    return {
        "agent_id": "ag-support",
        "model_id": "gpt-4o",
        "session_id": "automated-test",
        "span_type": "LLM",
        "input_tokens": 850,
        "output_tokens": 320,
        "latency_ms": 1250,
        "status": "SUCCESS",
        "task_completed": True,
        "error_code": None,
    }


def test_api_version():
    assert api.app.version == "2.0.0"


def test_health_endpoint(monkeypatch):
    connection = MagicMock()

    monkeypatch.setattr(
        api,
        "connect_db",
        lambda: connection,
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["database"] == "connected"


def test_database_unavailable(monkeypatch):

    def unavailable():
        raise RuntimeError("Test database unavailable")

    monkeypatch.setattr(
        api,
        "connect_db",
        unavailable,
    )

    response = client.get("/health")

    assert response.status_code == 503


def test_openapi_documentation():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/v1/traces" in response.json()["paths"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("latency_ms", -100),
        ("status", "INVALID"),
        ("span_type", "INVALID"),
        ("trace_id", "invalid-uuid"),
        ("timestamp", "invalid-date"),
    ],
)
def test_invalid_payload(valid_payload, field, value):

    valid_payload[field] = value

    response = client.post(
        "/v1/traces",
        json=valid_payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "field",
    ["agent_id", "model_id", "latency_ms"],
)
def test_missing_required_field(valid_payload, field):

    valid_payload.pop(field)

    response = client.post(
        "/v1/traces",
        json=valid_payload,
    )

    assert response.status_code == 422
