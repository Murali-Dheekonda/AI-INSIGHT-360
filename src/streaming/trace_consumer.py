import argparse
import json
import uuid
from datetime import datetime, timezone


def validate_trace(payload: dict) -> dict:
    required = ("trace_id", "timestamp", "model_id", "provider", "latency_ms", "cost_gbp", "status")
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"Missing trace fields: {missing}")
    return payload


def consume_traces(topic: str, count: int, bootstrap_servers: str, dry_run: bool = True) -> None:
    if dry_run:
        sample = {
            "trace_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_id": "gpt-4o-mini",
            "provider": "OpenAI",
            "latency_ms": 420.5,
            "cost_gbp": 0.0012,
            "status": "success",
        }
        for i in range(count):
            validated = validate_trace(dict(sample, trace_id=str(uuid.uuid4())))
            print(f"[DRY-RUN <- {topic} #{i + 1}] {json.dumps(validated)}")
        return

    try:
        from kafka import KafkaConsumer
    except ImportError as exc:
        raise RuntimeError("kafka-python is not installed. Run with --dry-run.") from exc

    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=True,
    )
    seen = 0
    for msg in consumer:
        validated = validate_trace(msg.value)
        print(f"[{topic}] {json.dumps(validated)}")
        seen += 1
        if seen >= count:
            break
    consumer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Insight 360 trace consumer stub")
    parser.add_argument("--topic", default="ai.traces.v1")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    consume_traces(args.topic, args.count, args.bootstrap_servers, dry_run=not args.live)
