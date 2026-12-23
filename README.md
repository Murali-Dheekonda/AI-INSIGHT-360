
## Recent Extensions (Phases 2B–2D)
- **Phase 2B (`src/assistant/`):** Streamlit analytics assistant backed by local PostgreSQL (`ai_insight_360`) snapshots and chat Q&A.
- **Phase 2C (`src/agents/`, `src/evaluation/`):** Lightweight TF-IDF RAG retrieval over `data/rag_docs/` plus an LLM-as-a-judge groundedness/relevance evaluator (designed to avoid C++ wheel/Python 3.15 build blockers).
- **Phase 2D (`dags/`, `src/streaming/`):** Airflow DAG skeleton (`ai_insight_360_pipeline.py`) and dry-run Kafka trace producer (`trace_producer.py`).

## Screenshots
- **Analytics Assistant:** ![Analytics Assistant](docs/screenshots/assistant.png)
- **GitHub Actions CI:** ![GitHub Actions CI](docs/screenshots/ci_green.png)

## Dashboards & Visuals
### Enterprise AI Command Centre
![Enterprise AI Command Centre](docs/screenshots/enterprise_ai_command_centre.png)

### Hallucination & Quality
![Hallucination & Quality](docs/screenshots/hallucination_quality.png)

### KPI - Cost Efficiency
![KPI - Cost Efficiency](docs/screenshots/kpi_cost_efficiency.png)

### Model Matrix
![Model Matrix](docs/screenshots/model_matrix.png)

### Daily Cost Anomalies
![Daily Cost Anomalies](docs/screenshots/daily_cost_anomalies.png)

### Business Impact & Decision Insight
![Business Impact & Decision Insight](docs/screenshots/business_impact_decision_insight.png)
