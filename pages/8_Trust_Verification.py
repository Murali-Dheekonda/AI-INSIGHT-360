"""Read-only trust metrics and decision replay from a recorded audit."""
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.evaluation.trust_audit import (
    DEFAULT_REPORT, FORMAT_VERSION, canonical_hash, key, metrics, read_report, replay_report, save_report,
)

st.set_page_config(page_title="Trust Verification | AI-INSIGHT-360", layout="wide")
st.title("Trust Verification")
st.caption("Independent anomaly models · Trace evidence · Reproducible decision replay")
st.info("Local operational ML validation. The source may be synthetic; model agreement "
        "and replay do not prove an LLM answer correct or a production incident real.")

if not DEFAULT_REPORT.exists():
    st.warning("No trust audit report yet. In the project terminal run:")
    st.code("python -m src.evaluation.trust_audit run --source csv", language="bash")
    st.stop()

try:
    report = read_report(DEFAULT_REPORT)
    if report["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported report format")
    if canonical_hash(report["traces"]) != report["snapshot_sha256"]:
        raise ValueError("Frozen telemetry snapshot hash mismatch")
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Could not load trust audit report: {exc}")
    st.stop()

st.caption(f"Source: {report['source']} | Frozen traces: {len(report['traces']):,} "
           f"| Recorded: {report['created_at']}")

if st.button("Replay full frozen snapshot", type="primary"):
    try:
        report["replay"] = replay_report(report)
        report["replayed_at"] = datetime.now(timezone.utc).isoformat()
        save_report(report, DEFAULT_REPORT)
        if all(row["replay_success"] for row in report["replay"]):
            st.success("Every recorded decision replayed successfully.")
        else:
            st.warning("One or more recorded decisions did not replay exactly.")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Replay rejected: {exc}")
        st.stop()

if report.get("replayed_at"):
    st.caption(f"Last replay: {report['replayed_at']}")

all_decisions = report["decisions"]
agents = sorted({r["agent_name"] for r in all_decisions})
selected = st.sidebar.multiselect("Agent", agents, default=agents)
scope = st.sidebar.selectbox("Decision scope", ["All", "Model disagreements", "Either model flagged"])
decisions = [r for r in all_decisions if r["agent_name"] in selected]
if scope == "Model disagreements":
    decisions = [r for r in decisions if r["isolation_forest_flag"] != r["lof_flag"]]
elif scope == "Either model flagged":
    decisions = [r for r in decisions if r["isolation_forest_flag"] or r["lof_flag"]]

if not decisions:
    st.info("No records match the selected filters.")
    st.stop()

m = metrics(decisions, report.get("replay"))
def pct(value):
    return "Not run" if value is None else f"{value:.2%}"

c1, c2, c3 = st.columns(3)
c1.metric("Model disagreement rate", pct(m["disagreement_rate"]))
c1.caption(f"{m['disagreements']} / {m['decisions']} agent-day decisions")
c2.metric("Evidence coverage", pct(m["evidence_coverage"]))
c2.caption(f"{m['evidence_verified']} / {m['decisions']} independently verified")
c3.metric("Decision replay success", pct(m["replay_success_rate"]))
c3.caption(f"{m['replay_successes']} / {m['replay_attempted']} attempted; "
           f"{m['decisions'] - m['replay_attempted']} not attempted")

st.subheader("Independent model decisions")
st.caption("Isolation Forest and Local Outlier Factor use the same frozen feature "
           "snapshot but distinct algorithms. Disagreement is a review signal, not an error rate.")
replayed = {key(r): r["replay_success"] for r in report.get("replay", [])}
rows = []
for decision in decisions:
    rows.append({
        "Date": decision["metric_date"],
        "Agent": decision["agent_name"],
        "Isolation Forest": "Flagged" if decision["isolation_forest_flag"] else "Normal",
        "Local Outlier Factor": "Flagged" if decision["lof_flag"] else "Normal",
        "Disagree": decision["isolation_forest_flag"] != decision["lof_flag"],
        "Evidence verified": decision["evidence_verified"],
        "Replay": ("Pass" if replayed[key(decision)] else "Fail")
                  if key(decision) in replayed else "Not attempted",
        "Trace count": decision["features"]["trace_count"],
    })
frame = pd.DataFrame(rows)
comparison = frame.groupby(["Agent", "Disagree"]).size().unstack(fill_value=0)
comparison = comparison.rename(columns={False: "Agree", True: "Disagree"})
st.bar_chart(comparison)
st.dataframe(frame, hide_index=True, width="stretch")
st.download_button("Download decision report", frame.to_csv(index=False).encode(),
                   "trust_decisions.csv", "text/csv")

st.subheader("Decision evidence explorer")
choice = st.selectbox("Agent-day to investigate", range(len(decisions)),
                      format_func=lambda i: f"{decisions[i]['metric_date']} | {decisions[i]['agent_name']}")
decision = decisions[choice]
st.json({**decision["features"], "isolation_forest_score": decision["isolation_forest_score"],
         "lof_score": decision["lof_score"], "evidence_verified": decision["evidence_verified"]})
trace_ids = set(decision["trace_ids"])
st.dataframe(pd.DataFrame([r for r in report["traces"] if r["trace_id"] in trace_ids]),
             hide_index=True, width="stretch")
st.caption(f"Snapshot SHA-256: {report['snapshot_sha256']}")
with st.expander("Metric definitions and reproducibility"):
    st.markdown("""
- **Disagreement:** differing binary flags divided by all selected agent-days.
- **Evidence coverage:** decisions whose complete source trace IDs and feature aggregates
  match a separate retrieval/aggregation pass, divided by all selected decisions.
- **Decision replay:** matching saved flags, scores, features and trace IDs after both
  models are rerun from the frozen snapshot, divided by attempts.
- Replay compares operational anomaly decisions, not LLM-generated text. Model agreement
  is not ground truth, and verified provenance is not a causal explanation.
""")
    st.json(report["config"])
