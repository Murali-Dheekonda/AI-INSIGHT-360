
import argparse
import json
import time

import requests
from kafka import KafkaConsumer


def validate_trace(payload):
    required = {
        "trace_id",
        "timestamp",
        "agent_id",
        "model_id",
        "latency_ms",
        "status",
    }

    missing = required - payload.keys()

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    return payload


def send_to_api(payload, api_url):
    for attempt in range(1, 4):
        try:
            response = requests.post(
                api_url,
                json=payload,
                timeout=15,
            )

            response.raise_for_status()
            return response.json()

        except requests.RequestException as exc:
            print(f"[RETRY {attempt}/3] {exc}")

            if attempt == 3:
                raise

            time.sleep(attempt * 2)


def consume_traces(topic, count, bootstrap_servers, api_url):
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id="ai360-ingestion-v2",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        max_poll_records=1,
        consumer_timeout_ms=30000,
    )

    inserted = 0
    duplicates = 0
    processed = 0

    try:
        for message in consumer:
            payload = validate_trace(
                json.loads(message.value.decode("utf-8"))
            )

            result = send_to_api(payload, api_url)

            status = result.get("status")

            if status == "inserted":
                inserted += 1

            elif status == "duplicate_ignored":
                duplicates += 1

            else:
                raise RuntimeError(
                    f"Unexpected API response: {result}"
                )

            consumer.commit()
            processed += 1

            print(
                f"[{status.upper()}] "
                f"Trace: {payload['trace_id']} "
                f"Offset: {message.offset}"
            )

            if processed >= count:
                break

    finally:
        consumer.close()

    print("\n--- INGESTION SUMMARY ---")
    print(f"Processed: {processed}")
    print(f"Inserted: {inserted}")
    print(f"Duplicates ignored: {duplicates}")

    if processed < count:
        print("Warning: fewer events received than requested.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI Insight 360 ingestion consumer"
    )

    parser.add_argument("--topic", default="ai.traces.v2")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--bootstrap-servers",
        default="127.0.0.1:9092",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000/v1/traces",
    )
    parser.add_argument("--live", action="store_true")

    args = parser.parse_args()

    if args.live:
        consume_traces(
            args.topic,
            args.count,
            args.bootstrap_servers,
            args.api_url,
        )
    else:
        print("Use --live to start Kafka ingestion.")
