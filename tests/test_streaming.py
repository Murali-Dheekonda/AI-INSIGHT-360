
import json
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from src.streaming import trace_producer as producer
from src.streaming import trace_consumer as consumer


def test_sample_trace_required_fields():
    payload = producer.build_sample_trace()

    required = {
        "trace_id",
        "timestamp",
        "agent_id",
        "model_id",
        "session_id",
        "span_type",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "status",
        "task_completed",
        "error_code",
    }

    assert required.issubset(payload)


def test_trace_uuid_validity():
    payload = producer.build_sample_trace()

    assert str(uuid.UUID(payload["trace_id"])) == payload["trace_id"]


def test_trace_timestamp_validity():
    payload = producer.build_sample_trace()

    timestamp = datetime.fromisoformat(payload["timestamp"])

    assert timestamp.tzinfo is not None


def test_unique_trace_ids():
    traces = [
        producer.build_sample_trace()
        for _ in range(100)
    ]

    ids = [trace["trace_id"] for trace in traces]

    assert len(set(ids)) == 100


def test_valid_token_and_latency_ranges():
    payload = producer.build_sample_trace()

    assert 100 <= payload["input_tokens"] <= 2500
    assert 50 <= payload["output_tokens"] <= 1000
    assert 300 <= payload["latency_ms"] <= 5000


@pytest.mark.parametrize(
    "status",
    ["SUCCESS", "ERROR", "TIMEOUT"],
)
def test_status_consistency(monkeypatch, status):

    monkeypatch.setattr(
        producer.random,
        "choices",
        lambda *args, **kwargs: [status],
    )

    payload = producer.build_sample_trace()

    assert payload["status"] == status
    assert payload["task_completed"] == (status == "SUCCESS")

    if status == "SUCCESS":
        assert payload["error_code"] is None
    else:
        assert payload["error_code"] == status


def test_producer_dry_run(capsys):

    producer.publish_traces(
        topic="test-topic",
        count=3,
        bootstrap_servers="127.0.0.1:9092",
        dry_run=True,
    )

    lines = capsys.readouterr().out.strip().splitlines()

    assert len(lines) == 3

    for line in lines:
        payload = json.loads(line)
        assert "trace_id" in payload


def test_consumer_valid_payload():

    payload = producer.build_sample_trace()

    assert consumer.validate_trace(payload) == payload


@pytest.mark.parametrize(
    "field",
    [
        "trace_id",
        "timestamp",
        "agent_id",
        "model_id",
        "latency_ms",
        "status",
    ],
)
def test_consumer_missing_fields(field):

    payload = producer.build_sample_trace()
    payload.pop(field)

    with pytest.raises(ValueError, match="Missing fields"):
        consumer.validate_trace(payload)


def test_api_forwarding_success(monkeypatch):

    payload = producer.build_sample_trace()

    response = MagicMock()
    response.json.return_value = {"status": "inserted"}

    post = MagicMock(return_value=response)

    monkeypatch.setattr(consumer.requests, "post", post)

    result = consumer.send_to_api(
        payload,
        "http://test-api/v1/traces",
    )

    assert result["status"] == "inserted"

    post.assert_called_once_with(
        "http://test-api/v1/traces",
        json=payload,
        timeout=15,
    )


def test_api_retry_then_success(monkeypatch):

    response = MagicMock()
    response.json.return_value = {"status": "inserted"}

    post = MagicMock(
        side_effect=[
            requests.ConnectionError("Temporary failure"),
            response,
        ]
    )

    sleep = MagicMock()

    monkeypatch.setattr(consumer.requests, "post", post)
    monkeypatch.setattr(consumer.time, "sleep", sleep)

    result = consumer.send_to_api(
        producer.build_sample_trace(),
        "http://test-api/v1/traces",
    )

    assert result["status"] == "inserted"
    assert post.call_count == 2

    sleep.assert_called_once_with(2)


def test_api_retry_exhaustion(monkeypatch):

    post = MagicMock(
        side_effect=requests.ConnectionError("Unavailable")
    )

    monkeypatch.setattr(consumer.requests, "post", post)
    monkeypatch.setattr(consumer.time, "sleep", MagicMock())

    with pytest.raises(requests.ConnectionError):

        consumer.send_to_api(
            producer.build_sample_trace(),
            "http://test-api/v1/traces",
        )

    assert post.call_count == 3


@pytest.mark.parametrize(
    "status",
    ["inserted", "duplicate_ignored"],
)
def test_commit_after_success(monkeypatch, status):

    payload = producer.build_sample_trace()

    message = SimpleNamespace(
        value=json.dumps(payload).encode("utf-8"),
        offset=0,
    )

    kafka_client = MagicMock()
    kafka_client.__iter__.return_value = iter([message])

    monkeypatch.setattr(
        consumer,
        "KafkaConsumer",
        lambda *args, **kwargs: kafka_client,
    )

    monkeypatch.setattr(
        consumer,
        "send_to_api",
        lambda *args: {"status": status},
    )

    consumer.consume_traces(
        "test-topic",
        1,
        "127.0.0.1:9092",
        "http://test-api/v1/traces",
    )

    kafka_client.commit.assert_called_once()
    kafka_client.close.assert_called_once()


def test_no_commit_on_api_failure(monkeypatch):

    payload = producer.build_sample_trace()

    message = SimpleNamespace(
        value=json.dumps(payload).encode("utf-8"),
        offset=0,
    )

    kafka_client = MagicMock()
    kafka_client.__iter__.return_value = iter([message])

    monkeypatch.setattr(
        consumer,
        "KafkaConsumer",
        lambda *args, **kwargs: kafka_client,
    )

    monkeypatch.setattr(
        consumer,
        "send_to_api",
        MagicMock(
            side_effect=requests.ConnectionError("API failed")
        ),
    )

    with pytest.raises(requests.ConnectionError):

        consumer.consume_traces(
            "test-topic",
            1,
            "127.0.0.1:9092",
            "http://test-api/v1/traces",
        )

    kafka_client.commit.assert_not_called()
    kafka_client.close.assert_called_once()
