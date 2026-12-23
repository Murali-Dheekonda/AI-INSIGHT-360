
## Recent Extensions (Phases 2B–2D)
- **Phase 2B (`src/assistant/`):** Streamlit analytics assistant backed by local PostgreSQL (`ai_insight_360`) snapshots and chat Q&A.
- **Phase 2C (`src/agents/`, `src/evaluation/`):** Lightweight TF-IDF RAG retrieval over `data/rag_docs/` plus an LLM-as-a-judge groundedness/relevance evaluator (designed to avoid C++ wheel/Python 3.15 build blockers).
- **Phase 2D (`dags/`, `src/streaming/`):** Airflow DAG skeleton (`ai_insight_360_pipeline.py`) and dry-run Kafka trace producer (`trace_producer.py`).

## Screenshots
- **Analytics Assistant:** ![Analytics Assistant](docs/screenshots/assistant.png)
- **GitHub Actions CI:** ![GitHub Actions CI](docs/screenshots/ci_green.png)
