
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ml import anomaly_detection as anomaly


COLUMNS = [
    "metric_date",
    "agent_name",
    "trace_count",
    "avg_latency_ms",
    "total_cost_gbp",
    "error_rate",
]


def sample_records(count=50):

    start = date(2026, 10, 1)

    records = [
        (
            start + timedelta(days=i),
            "Customer Support Copilot",
            100 + (i % 5),
            1000.0 + (i % 10),
            0.50 + (i % 5) * 0.01,
            0.02,
        )
        for i in range(count)
    ]

    return records


def mock_database(monkeypatch, records):

    connection = MagicMock()
    connection.__enter__.return_value = connection

    cursor = connection.cursor.return_value.__enter__.return_value

    cursor.fetchall.return_value = records

    cursor.description = [
        SimpleNamespace(name=column)
        for column in COLUMNS
    ]

    monkeypatch.setattr(
        anomaly,
        "connect_db",
        lambda: connection,
    )

    return cursor


@pytest.mark.parametrize("count", [0, 5, 9])
def test_insufficient_data(monkeypatch, count):

    cursor = mock_database(
        monkeypatch,
        sample_records(count),
    )

    anomaly.main()

    cursor.executemany.assert_not_called()


def test_anomaly_output_count(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    assert len(rows) == 50


def test_anomaly_score_validity(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    assert all(np.isfinite(row[7]) for row in rows)


def test_anomaly_flag_type(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    assert all(isinstance(row[6], bool) for row in rows)


def test_extreme_outlier_detection(monkeypatch):

    records = sample_records()

    records.append(
        (
            date(2026, 12, 1),
            "Customer Support Copilot",
            10000,
            50000.0,
            500.0,
            0.99,
        )
    )

    cursor = mock_database(monkeypatch, records)

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    assert rows[-1][6] is True
    assert rows[-1][7] < 0


def test_reproducible_anomaly_detection(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    first = cursor.executemany.call_args.args[1]

    anomaly.main()

    second = cursor.executemany.call_args.args[1]

    assert first == second


def test_unique_agent_date_records(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    keys = [(row[0], row[1]) for row in rows]

    assert len(keys) == len(set(keys))


def test_anomaly_score_consistency(monkeypatch):

    cursor = mock_database(
        monkeypatch,
        sample_records(),
    )

    anomaly.main()

    rows = cursor.executemany.call_args.args[1]

    for row in rows:

        if row[7] < 0:
            assert row[6] is True

        elif row[7] > 0:
            assert row[6] is False
