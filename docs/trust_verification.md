# V2.1 — Trust Verification

Community feedback highlighted three complementary metrics: independent model
disagreement, evidence coverage and trace replay. This release implements
them for AI-INSIGHT-360's **operational anomaly decisions**, without requiring
paid LLM services or modifying historical telemetry.

## Architecture

1. Read the repository's synthetic telemetry export, or fetch the existing
   PostgreSQL overview view in read-only mode. Keep trace UUID, date, agent,
   observed latency, cost and status. Deduplicate identical projected trace
   IDs, and reject conflicting duplicates or invalid measures.
2. Freeze the selected fields and record their SHA-256 hash.
3. Aggregate trace count, mean latency, total cost and error rate by agent-day.
   Fit independent Isolation Forest (the existing baseline configuration)
   and Local Outlier Factor (standardised features, up to 20 neighbours).
4. Independently regroup the frozen source traces using standard Python.
   Check each decision's full set of trace UUIDs and feature calculations
   against those independently retrieved values.
5. Save source rows, model configuration and dependency versions, feature
   values, model flags/scores and verification results in a local JSON report.
   Reload it and rerun both models; compare every original decision with the
   recomputed decision. The Streamlit page reads the report and can repeat
   the replay without fetching updated data.

## Metric definitions

| Metric | Numerator | Denominator |
| --- | --- | --- |
| Model disagreement rate | Agent-days where Isolation Forest and LOF flags differ | All audited agent-days |
| Evidence coverage | Agent-days with a complete independently checked trace ID set and matching feature values | All audited agent-days |
| Decision replay success | Agent-days whose saved flags, scores, feature values, and trace IDs match replay | Attempted agent-days |

An empty denominator is not a measured 0%; replay not yet attempted is N/A.
A rejected replay (e.g. snapshot changed or versions differ) is an error, not
a successful attempt. Disagreement is an investigation signal, not a
misclassification rate.

## Local execution (PowerShell)

From the existing project directory and activated virtual environment:

```powershell
python -m src.evaluation.trust_audit run --source csv
python -m src.evaluation.trust_audit replay
python -m unittest discover -s tests -p "test_trust_audit.py" -v
python -m streamlit run app.py
```

Open **Trust Verification** in the Streamlit sidebar. It adds three KPIs,
agreement by agent, a filterable decision table, an export and a trace evidence
explorer. Select **Replay full frozen snapshot** to repeat the computation.

For the currently running PostgreSQL database instead of the bundled export:

```powershell
python -m src.evaluation.trust_audit run --source postgres
```

The database must already be configured using the project's private .env and
reachable. This command reads the existing view and writes only a local report;
no schema migration or re-seeding is needed. Re-running the command replaces
the current local report; copy it to a private location first if historical
comparisons are needed. Reports are stored under the ignored data/audit/
directory and should not be committed, especially with non-synthetic telemetry.

## Verified offline demonstration

On the repository's checked-in 3,000-record synthetic CSV, in an environment
with Python 3.12, scikit-learn 1.8.0, pandas 2.2.3 and NumPy 2.3.5:

- 124 distinct agent-day decisions.
- 2 model disagreements / 124 decisions (1.61%).
- 124 independently verified evidence sets / 124 decisions (100%).
- 124 matching decision replays / 124 attempts (100%).

The repository's README describes a later local database containing 3,101
traces; the numbers above come from the checked-in CSV, not that database.
Model outputs can change on a different snapshot or library version. Replay
rejects a changed recorded configuration/dependency version or a corrupted
snapshot; it is designed for same-environment reproducibility.

## Limitations and next steps

- These are two distinct **operational anomaly detection models**, not two LLM
  providers independently evaluating generated answers.
- The independent evidence pass uses the same frozen trace data, aggregated
  by a different implementation. It establishes provenance and feature
  consistency, not causal explanation or factual correctness.
- Agent-day anomaly decisions are replayed from trace-level inputs. The
  original LLM prompts, responses, retrieval documents, tool calls and
  versions are absent from the synthetic telemetry, so historical LLM
  generation replay is not possible with this export.
- Agreement does not prove correctness; both unsupervised models can miss
  incidents. Human review or labelled incidents are needed to measure
  detection quality.
- Snapshot hashes detect accidental changes; they are not signed or
  tamper-proof.
- The audit is run manually; the existing Prefect jobs and database tables are
  intentionally unchanged. Future work may persist versioned audit runs in
  PostgreSQL, schedule the audit in Prefect and integrate two independently
  configured local LLMs plus captured retrieval/tool artifacts.
