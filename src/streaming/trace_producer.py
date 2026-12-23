import argparse
import json
import uuid
from datetime import datetime, timezone


def build_sample_trace(model_id: str = "gpt-4o-mini", provider: str = "OpenAI") -> dict:
    return {
        "trace_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "provider": provider,
        "latency_ms": 420.5,
        "cost_gbp": 0.0012,
        "status": "success",
    }


def publish_traces(topic: str, count: int, bootstrap_servers: str, dry_run: bool = True) -> None:
    payloads = [build_sample_trace() for _ in range(count)]

    if dry_run:
        for item in payloads:
            print(f"[DRY-RUN -> {topic}] {json.dumps(item)}")
        return

    try:
        from kafka import KafkaProducer  # Optional dependency when running a live broker
    except ImportError as exc:
        raise RuntimeError(
            "kafka-python is not installed. Run with --dry-run or install kafka-python."
        ) from exc

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    for item in payloads:
        producer.send(topic, value=item)
    producer.flush()
    producer.close()
    print(f"Published {count} traces to {topic} ({bootstrap_servers}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Insight 360 trace producer stub")
    parser.add_argument("--topic", default="ai.traces.v1")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--live", action="store_true", help="Send to a real Kafka broker")
    args = parser.parse_args()

    publish_traces(
        topic=args.topic,
        count=args.count,
        bootstrap_servers=args.bootstrap_servers,
        dry_run=not args.live,
    )
