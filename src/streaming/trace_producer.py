
import argparse
import json
import random
import uuid
from datetime import datetime, timezone


def build_sample_trace():
    status = random.choices(
        ["SUCCESS", "ERROR", "TIMEOUT"],
        weights=[92, 5, 3],
    )[0]

    return {
        "trace_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_id": random.choice([
            "ag-support",
            "ag-rag-docs",
            "ag-finance",
            "ag-reports",
        ]),
        "model_id": random.choice([
            "gpt-4o-mini",
            "gpt-4o",
            "claude-sonnet",
            "gemini-flash",
        ]),
        "session_id": f"kafka-{uuid.uuid4().hex[:12]}",
        "span_type": "LLM",
        "input_tokens": random.randint(100, 2500),
        "output_tokens": random.randint(50, 1000),
        "latency_ms": random.randint(300, 5000),
        "status": status,
        "task_completed": status == "SUCCESS",
        "error_code": None if status == "SUCCESS" else status,
    }


def publish_traces(topic, count, bootstrap_servers, dry_run=True):
    payloads = [build_sample_trace() for _ in range(count)]

    if dry_run:
        for payload in payloads:
            print(json.dumps(payload))
        return

    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        acks="all",
        retries=3,
    )

    try:
        for payload in payloads:
            metadata = producer.send(
                topic,
                key=payload["trace_id"].encode("utf-8"),
                value=json.dumps(payload).encode("utf-8"),
            ).get(timeout=30)

            print(
                f"[PUBLISHED] {payload['trace_id']} "
                f"partition={metadata.partition} "
                f"offset={metadata.offset}"
            )

        producer.flush()

    finally:
        producer.close()

    print(f"Successfully published {count} events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI Insight 360 telemetry producer"
    )

    parser.add_argument("--topic", default="ai.traces.v2")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--bootstrap-servers",
        default="127.0.0.1:9092",
    )
    parser.add_argument("--live", action="store_true")

    args = parser.parse_args()

    publish_traces(
        args.topic,
        args.count,
        args.bootstrap_servers,
        dry_run=not args.live,
    )
