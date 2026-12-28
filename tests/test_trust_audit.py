"""Trust audit tests runnable with unittest or the project's pytest CI."""
import copy
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from uuid import UUID

from src.evaluation import trust_audit as audit


def fixtures():
    records = []
    for i in range(24):
        for j in range(3):
            records.append({
                "trace_id": str(UUID(int=3*i+j+1)),
                "trace_date": (date(2026, 11, 1) + timedelta(days=i)).isoformat(),
                "agent_name": "Audit Agent",
                "total_latency_ms": 1000+i*2+j if i < 23 else 20000+j,
                "total_cost_gbp": 0.01+i*0.0001 if i < 23 else 1.0,
                "status": "SUCCESS" if i < 23 else "ERROR",
            })
    return records


class TrustAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = audit.normalize_traces(fixtures())
        cls.report = audit.create_report(cls.traces, "test-fixture")

    def test_all_source_groups_evaluated(self):
        self.assertEqual(len(self.report["decisions"]), 24)
        self.assertEqual(sum(d["features"]["trace_count"] for d in self.report["decisions"]), 72)

    def test_both_model_outputs_are_actual_flags(self):
        for decision in self.report["decisions"]:
            self.assertIsInstance(decision["isolation_forest_flag"], bool)
            self.assertIsInstance(decision["lof_flag"], bool)
        self.assertTrue(any(d["isolation_forest_flag"] for d in self.report["decisions"]))
        self.assertTrue(any(d["lof_flag"] for d in self.report["decisions"]))

    def test_replay_reproduces_all_decisions(self):
        replay = audit.replay_report(self.report)
        self.assertEqual(len(replay), 24)
        self.assertTrue(all(r["replay_success"] for r in replay))

    def test_evidence_independent_aggregation(self):
        evidence = audit.independent_evidence(self.traces)
        self.assertTrue(all(audit.evidence_matches(d, evidence)
                            for d in self.report["decisions"]))
        bad = copy.deepcopy(self.report["decisions"][0])
        bad["features"]["avg_latency_ms"] += 20
        self.assertFalse(audit.evidence_matches(bad, evidence))
        bad = copy.deepcopy(self.report["decisions"][0])
        bad["trace_ids"].pop()
        self.assertFalse(audit.evidence_matches(bad, evidence))

    def test_modified_decision_fails_replay(self):
        altered = copy.deepcopy(self.report)
        altered["decisions"][0]["lof_flag"] = not altered["decisions"][0]["lof_flag"]
        replay = audit.replay_report(altered)
        self.assertEqual(sum(r["replay_success"] for r in replay), 23)

    def test_modified_snapshot_is_rejected(self):
        altered = copy.deepcopy(self.report)
        altered["traces"][0]["total_latency_ms"] += 100
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.replay_report(altered)

    def test_incompatible_environment_is_rejected(self):
        altered = copy.deepcopy(self.report)
        altered["config"]["versions"]["sklearn"] = "different"
        with self.assertRaisesRegex(ValueError, "environment/config"):
            audit.replay_report(altered)

    def test_metrics_denominator_and_no_replay(self):
        rows = [
            {"metric_date": "2026-11-01", "agent_name": "A",
             "isolation_forest_flag": True, "lof_flag": False, "evidence_verified": True},
            {"metric_date": "2026-11-02", "agent_name": "A",
             "isolation_forest_flag": False, "lof_flag": False, "evidence_verified": False},
        ]
        m = audit.metrics(rows)
        self.assertEqual(m["disagreement_rate"], 0.5)
        self.assertEqual(m["evidence_coverage"], 0.5)
        self.assertIsNone(m["replay_success_rate"])
        m = audit.metrics(rows, [{"metric_date":"2026-11-01","agent_name":"A","replay_success":False}])
        self.assertEqual(m["replay_attempted"], 1)
        self.assertEqual(m["replay_success_rate"], 0.0)

    def test_duplicate_handling(self):
        source = fixtures()
        self.assertEqual(len(audit.normalize_traces(source + [source[0]])), 72)
        conflict = {**source[0], "status": "ERROR"}
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            audit.normalize_traces(source + [conflict])

    def test_missing_or_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "No telemetry"):
            audit.normalize_traces([])
        bad = {**fixtures()[0], "total_cost_gbp": -1}
        with self.assertRaisesRegex(ValueError, "Invalid telemetry"):
            audit.normalize_traces([bad])
        with self.assertRaisesRegex(ValueError, "At least 10"):
            audit.evaluate(self.traces[:3])

    def test_report_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            audit.save_report(self.report, path)
            reread = audit.read_report(path)
            self.assertEqual(self.report, reread)
            self.assertTrue(all(r["replay_success"] for r in audit.replay_report(reread)))

    def test_missing_decision_keys_rejected(self):
        altered = copy.deepcopy(self.report)
        altered["decisions"].pop()
        with self.assertRaisesRegex(ValueError, "do not cover"):
            audit.replay_report(altered)


if __name__ == "__main__":
    unittest.main()
