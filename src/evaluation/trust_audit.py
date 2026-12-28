"""Offline anomaly-decision verification on a frozen telemetry snapshot.

This evaluates operational ML anomaly decisions, not the correctness of LLM text.
No model API calls, database writes or network access are needed for CSV mode.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data/processed/tableau_trace_overview.csv"
DEFAULT_REPORT = ROOT / "data/audit/trust_audit.json"
FEATURES = ("trace_count", "avg_latency_ms", "total_cost_gbp", "error_rate")
FIELDS = ("trace_id", "trace_date", "agent_name", "total_latency_ms",
          "total_cost_gbp", "status")
FORMAT_VERSION = 1
CONFIG = {
    "isolation_forest": {"contamination": 0.08, "random_state": 42,
                         "n_estimators": 100, "n_jobs": 1},
    "local_outlier_factor": {"contamination": 0.08, "max_neighbors": 20,
                             "scaling": "standard", "n_jobs": 1},
    "score_precision": 8,
    "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__},
}


def canonical_hash(data) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_traces(records) -> list[dict]:
    """Keep only audit-relevant fields and reject ambiguous/invalid telemetry."""
    unique = {}
    for row in records:
        try:
            trace_id = str(UUID(str(row["trace_id"])))
            agent = str(row["agent_name"] or "").strip()
            status = str(row["status"] or "").strip().upper()
            day = date.fromisoformat(str(row["trace_date"])[:10]).isoformat()
            latency = float(row["total_latency_ms"])
            cost = float(row["total_cost_gbp"])
            if (not agent or not status or not math.isfinite(latency)
                    or not math.isfinite(cost) or latency < 0 or cost < 0):
                raise ValueError("missing or invalid trace fields")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid telemetry row: {exc}") from exc
        item = dict(zip(FIELDS, (trace_id, day, agent, latency, cost, status)))
        # The existing overview can repeat traces when there are multiple evaluations.
        # Identical projected telemetry is counted once; conflicting copies fail closed.
        if trace_id in unique and unique[trace_id] != item:
            raise ValueError(f"Conflicting duplicate trace ID: {trace_id}")
        unique[trace_id] = item
    if not unique:
        raise ValueError("No telemetry available for audit")
    return sorted(unique.values(), key=lambda r: r["trace_id"])


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return normalize_traces(csv.DictReader(file))


def load_postgres() -> list[dict]:
    """Read the existing telemetry view; never mutate the source database."""
    from src.db_config import connect_db
    with connect_db() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute("""
            SELECT trace_id, trace_date::date, agent_name, total_latency_ms,
                   total_cost_gbp, status
            FROM public.vw_tableau_trace_overview
            ORDER BY trace_id
        """).fetchall()
    return normalize_traces(dict(zip(FIELDS, row)) for row in rows)


def aggregate_for_models(traces: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(traces)
    frame["error"] = frame["status"] != "SUCCESS"
    daily = frame.groupby(["trace_date", "agent_name"], sort=True).agg(
        trace_count=("trace_id", "size"),
        avg_latency_ms=("total_latency_ms", "mean"),
        total_cost_gbp=("total_cost_gbp", "sum"),
        error_rate=("error", "mean"),
        trace_ids=("trace_id", lambda s: sorted(s.tolist())),
    ).reset_index()
    if len(daily) < 10:
        raise ValueError("At least 10 agent-day records are required")
    return daily


def independent_evidence(traces: list[dict]) -> dict:
    """Independent trace retrieval/aggregation, not the model's pandas groupby."""
    groups = defaultdict(list)
    for trace in traces:
        groups[(trace["trace_date"], trace["agent_name"])].append(trace)
    evidence = {}
    for (day, agent), rows in groups.items():
        n = len(rows)
        evidence[(day, agent)] = {
            "trace_ids": sorted(r["trace_id"] for r in rows),
            "features": {
                "trace_count": n,
                "avg_latency_ms": math.fsum(r["total_latency_ms"] for r in rows) / n,
                "total_cost_gbp": math.fsum(r["total_cost_gbp"] for r in rows),
                "error_rate": sum(r["status"] != "SUCCESS" for r in rows) / n,
            },
        }
    return evidence


def evidence_matches(decision: dict, lookup: dict) -> bool:
    """Verify complete IDs and feature values against independent retrieval."""
    try:
        observed = lookup[(decision["metric_date"], decision["agent_name"])]
        if not observed["trace_ids"] or decision["trace_ids"] != observed["trace_ids"]:
            return False
        return all(math.isclose(float(decision["features"][name]),
                                float(observed["features"][name]),
                                rel_tol=1e-9, abs_tol=1e-9) for name in FEATURES)
    except (KeyError, TypeError, ValueError):
        return False


def evaluate(traces: list[dict]) -> list[dict]:
    """Two different unsupervised models independently classify agent-days."""
    daily = aggregate_for_models(traces)
    matrix = daily[list(FEATURES)].astype(float).to_numpy()

    forest = IsolationForest(**CONFIG["isolation_forest"])
    primary = forest.fit_predict(matrix)
    primary_scores = forest.decision_function(matrix)

    scaled = StandardScaler().fit_transform(matrix)
    secondary_model = LocalOutlierFactor(
        contamination=CONFIG["local_outlier_factor"]["contamination"],
        n_neighbors=min(CONFIG["local_outlier_factor"]["max_neighbors"], len(daily) - 1),
        n_jobs=1,
    )
    secondary = secondary_model.fit_predict(scaled)
    secondary_scores = secondary_model.negative_outlier_factor_
    evidence = independent_evidence(traces)

    decisions = []
    for i, row in enumerate(daily.itertuples(index=False)):
        decision = {
            "metric_date": row.trace_date,
            "agent_name": row.agent_name,
            "trace_ids": row.trace_ids,
            "features": {name: int(getattr(row, name)) if name == "trace_count"
                         else float(getattr(row, name)) for name in FEATURES},
            "isolation_forest_flag": bool(primary[i] == -1),
            "isolation_forest_score": round(float(primary_scores[i]), CONFIG["score_precision"]),
            "lof_flag": bool(secondary[i] == -1),
            "lof_score": round(float(secondary_scores[i]), CONFIG["score_precision"]),
        }
        decision["evidence_verified"] = evidence_matches(decision, evidence)
        decisions.append(decision)
    return decisions


def key(decision):
    return (decision["metric_date"], decision["agent_name"])


def compare_decisions(original, replayed) -> list[dict]:
    index = {key(row): row for row in replayed}
    if len(index) != len(replayed):
        raise ValueError("Replay returned duplicate decision keys")
    result = []
    for record in original:
        other = index.get(key(record))
        # Compare full decisions, including scores, feature values, and trace IDs.
        same = other is not None and canonical_hash(record) == canonical_hash(other)
        result.append({"metric_date": record["metric_date"],
                       "agent_name": record["agent_name"], "replay_success": same})
    return result


def create_report(traces, source: str) -> dict:
    frozen = normalize_traces(traces)
    return {
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "snapshot_sha256": canonical_hash(frozen),
        "config": CONFIG,
        "traces": frozen,
        "decisions": evaluate(frozen),
    }


def replay_report(report: dict) -> list[dict]:
    if report.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported report format")
    if report.get("config") != CONFIG:
        raise ValueError("Replay environment/config differs from the recorded run")
    if canonical_hash(report["traces"]) != report["snapshot_sha256"]:
        raise ValueError("Frozen telemetry snapshot hash mismatch")
    original = report["decisions"]
    if len({key(r) for r in original}) != len(original):
        raise ValueError("Duplicate saved decision keys")
    replayed = evaluate(normalize_traces(report["traces"]))
    if {key(r) for r in original} != {key(r) for r in replayed}:
        raise ValueError("Saved decisions do not cover the frozen snapshot")
    return compare_decisions(original, replayed)


def metrics(decisions, replay_results=None) -> dict:
    total = len(decisions)
    disagreements = sum(d["isolation_forest_flag"] != d["lof_flag"] for d in decisions)
    verified = sum(d["evidence_verified"] for d in decisions)
    replay_index = {key(r): r["replay_success"] for r in (replay_results or [])}
    attempted = sum(key(d) in replay_index for d in decisions)
    successful = sum(replay_index.get(key(d), False) for d in decisions)
    return {
        "decisions": total,
        "disagreements": disagreements,
        "disagreement_rate": disagreements / total if total else None,
        "evidence_verified": verified,
        "evidence_coverage": verified / total if total else None,
        "replay_attempted": attempted,
        "replay_successes": successful,
        "replay_success_rate": successful / attempted if attempted else None,
    }


def save_report(report, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids partially written reports.
    temp = path.with_suffix(path.suffix + ".tmp")
    try:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def format_summary(report, replay):
    m = metrics(report["decisions"], replay)
    def pct(value):
        return f"{value:.2%}" if value is not None else "N/A"
    return (
        f"Source traces: {len(report['traces']):,}\n"
        f"Agent-day decisions: {m['decisions']:,}\n"
        f"Model disagreement: {m['disagreements']}/{m['decisions']} "
        f"({pct(m['disagreement_rate'])})\n"
        f"Evidence coverage: {m['evidence_verified']}/{m['decisions']} "
        f"({pct(m['evidence_coverage'])})\n"
        f"Decision replay: {m['replay_successes']}/{m['replay_attempted']} "
        f"({pct(m['replay_success_rate'])})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Record and replay two independent model decisions")
    run.add_argument("--source", choices=["csv", "postgres"], default="csv")
    run.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    run.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    replay = sub.add_parser("replay", help="Re-execute a saved snapshot")
    replay.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.command == "run":
        traces = load_csv(args.csv) if args.source == "csv" else load_postgres()
        source = f"csv:{args.csv.name}" if args.source == "csv" else "postgresql:vw_tableau_trace_overview"
        report = create_report(traces, source)
        save_report(report, args.report)
    report = read_report(args.report)
    results = replay_report(report)
    report["replay"] = results
    report["replayed_at"] = datetime.now(timezone.utc).isoformat()
    save_report(report, args.report)
    print(format_summary(report, results))
    print(f"Report: {args.report}")
    if not all(r["replay_success"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
