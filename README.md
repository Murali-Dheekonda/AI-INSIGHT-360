
# AI-INSIGHT-360

An AI agent monitoring and analytics platform built to explore how
organisations can monitor AI application reliability, performance,
usage and operating costs.

The project combines data engineering, machine learning, API
development, workflow orchestration and business intelligence
in a single local analytics environment.

## Project Demonstration

Watch the 4K walkthrough of AI-INSIGHT-360.

[Download 4K demonstration video](https://github.com/Murali-Dheekonda/AI-INSIGHT-360/releases/download/v2.0.0/AI-INSIGHT-360_Demo_4K.mp4)

[View V2.0 release and project assets](https://github.com/Murali-Dheekonda/AI-INSIGHT-360/releases/tag/v2.0.0)

## Why I Built This Project

As AI agents become more widely used, monitoring their performance
becomes increasingly important.

I wanted to explore how telemetry from multiple AI agents and
language models could be collected, processed and analysed to
answer practical engineering and business questions:

- Which models provide the best balance of cost and performance?
- Are agents meeting their latency targets?
- Can unusual behaviour be detected automatically?
- How can future AI operating costs be estimated?
- How can monitoring data support better engineering decisions?

## Project Results

The following results were recorded during local testing using
synthetic telemetry.

| Metric | Result |
|---|---:|
| Telemetry records | 3,101 |
| AI models monitored | 4 |
| AI agents | 4 |
| Total simulated cost | £13.10 |
| Average latency | 2,058 ms |
| Task success rate | 92.23% |
| SLA compliance | 91.81% |
| Kafka events processed | 100 |
| Kafka consumer lag after batch | 0 |
| Automated tests passed | 111 |
| Streamlit pages | 8 |
| Tableau dashboards | 6 |

## System Architecture

```mermaid
flowchart TD
    A[Synthetic AI Telemetry] --> B[Apache Kafka]
    B --> C[Python Consumer]
    C --> D[FastAPI]
    D --> E[(PostgreSQL)]
    E --> F[Streamlit Dashboard]
    E --> G[Tableau Analytics]
    E --> H[Local Analytics Assistant]
    I[Prefect Orchestration] --> J[Anomaly Detection]
    I --> K[Cost Forecasting]
    I --> L[Model Benchmarking]
    E --> J
    E --> K
    E --> L
    J --> E
    K --> E
    L --> E
```

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, SQL |
| Database | PostgreSQL |
| Streaming | Apache Kafka |
| API development | FastAPI, Pydantic |
| Machine learning | Scikit-learn, XGBoost |
| Data processing | Pandas, NumPy |
| Orchestration | Prefect |
| Visualisation | Streamlit, Plotly, Tableau |
| Infrastructure | Docker Compose |
| Testing | Pytest |
| CI configuration | GitHub Actions |
| Version control | Git, GitHub |

## Dashboard Features

### 1. Overview

Monitor trace volume, model usage, latency, simulated costs,
task success, SLA compliance and evaluation metrics.

### 2. Model Performance

Compare language models using latency, cost, task completion
and available evaluation scores.

### 3. Anomaly Detection

Identify unusual agent behaviour using Isolation Forest
and daily operational metrics.

### 4. Cost Forecasting

Compare forecasting models and generate a 14-day
operating cost forecast.

### 5. Data Engineering

Inspect database tables, data quality checks and the
logical data pipeline architecture.

### 6. AI Assistant

Query monitoring data using local analytics and
document retrieval without requiring a paid API.

### 7. Tableau Analytics

Explore six Tableau dashboard screenshots covering
AI operational and business intelligence metrics.

### 8. System Health

Inspect the availability of PostgreSQL, FastAPI,
Kafka, Prefect and the dashboard runtime.

## Machine Learning

### Anomaly Detection

Isolation Forest is used to identify unusual agent-day
observations based on request volume, latency, cost
and error rate.

The latest verified pipeline produced 129 agent-day
observations, including 11 flagged anomalies.

### Cost Forecasting

I compared four forecasting approaches using
rolling-origin validation.

| Model | Validation MAE | Validation RMSE |
|---|---:|---:|
| Moving average | 0.149523 | 0.202757 |
| Seasonal naive | 0.156108 | 0.202431 |
| XGBoost | 0.167382 | 0.215123 |
| Naive baseline | 0.171228 | 0.223234 |

The moving-average model performed best on the
available validation data, reducing MAE by approximately
12.68% compared with the naive baseline.

This was an important finding because the more complex
XGBoost model did not outperform the simpler approach
on this small dataset.

### Model Benchmarking

Models are compared using a weighted utility score
based on quality, latency and cost.

These recommendations are specific to the synthetic
dataset and configured scoring assumptions.

## Data Engineering

The ingestion pipeline uses Apache Kafka, a Python
consumer, FastAPI and PostgreSQL.

Key implementation features include:

- Structured telemetry events
- UUID-based trace identification
- API request validation
- Duplicate trace handling
- Database transactions
- Kafka offset commits after successful ingestion
- Retry handling
- SQL-based data quality checks

A local streaming demonstration processed 100 Kafka
events, with zero remaining consumer lag after completion.

## Workflow Orchestration

Prefect coordinates the analytics workflow:

1. Database health check
2. Data validation
3. Anomaly detection
4. Cost forecasting
5. Model benchmarking
6. Output validation
7. Pipeline summary

The workflow supports manual execution and a configured
daily schedule at 08:00 Europe/London.

Scheduled execution requires the local Prefect server,
scheduler and database to remain available.

## Testing

The project includes 111 automated tests covering:

- API validation
- Database ingestion
- Duplicate handling
- Kafka producer and consumer logic
- Anomaly detection
- Forecasting and model selection
- Benchmarking
- Workflow orchestration

Latest local test result:

```text
111 passed in 11.77s
```

Run the tests:

```bash
python -m pytest tests -q
```

Database integration tests require a configured PostgreSQL
instance and RUN_DB_TESTS=1.

A GitHub Actions workflow is configured for continuous
integration. Remote execution is pending verification.

## Security

- Database credentials are managed through environment variables.
- The private .env file is excluded from version control.
- An .env.example file provides configuration guidance.
- PostgreSQL and Kafka ports are restricted to localhost.
- API inputs are validated before database insertion.

The project is designed as a local development environment,
not a production-hardened deployment.

## Project Structure

```text
AI-INSIGHT-360/
├── .github/workflows/
├── .streamlit/
├── dashboards/
├── data/
├── docs/
├── ml/
├── pages/
├── sql/
├── src/
│   ├── agents/
│   ├── dashboard/
│   ├── evaluation/
│   ├── ingestion/
│   ├── orchestration/
│   ├── streaming/
│   └── db_config.py
├── tests/
├── .env.example
├── app.py
├── docker-compose.yml
├── docker-compose.kafka.yml
├── requirements.txt
└── requirements-ci.txt
```

## Local Setup

Requirements:

- Python 3.12
- Docker Desktop
- Git

Clone the repository:

```bash
git clone https://github.com/Murali-Dheekonda/AI-INSIGHT-360.git
cd AI-INSIGHT-360
```

Create a Python virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the private environment configuration:

```powershell
Copy-Item .env.example .env
```

Set a private database password in .env before starting
PostgreSQL.

```bash
docker compose up -d
```

For a new demonstration database, generate synthetic telemetry:

```bash
python -m src.ingestion.generate_synthetic_traces
```

Run the analytics modules:

```bash
python -m ml.anomaly_detection
python -m ml.cost_forecasting
python -m ml.model_benchmarking
```

Start FastAPI:

```bash
python -m uvicorn src.ingestion.api:app --host 127.0.0.1 --port 8000
```

In a separate terminal, start Streamlit:

```bash
python -m streamlit run app.py
```

Local interfaces:

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Prefect UI, when running: http://localhost:4200

## Limitations

- Telemetry is synthetic rather than collected from production.
- Forecast validation uses a limited historical dataset.
- Model quality scores are based on available evaluation records.
- Tableau dashboards are currently presented as screenshots.
- Local service availability depends on the host machine.
- Production authentication, distributed deployment and
  comprehensive observability are outside the current scope.

## V2.1 — Trust Verification

A community-feedback-driven extension for independent anomaly decisions,
trace evidence coverage and reproducibility. The local audit compares
Isolation Forest with Local Outlier Factor, verifies source trace IDs and
feature aggregates, and replays decisions from a frozen telemetry snapshot.
It adds the **Trust Verification** Streamlit page without changing the
existing telemetry or ML tables.

```powershell
python -m src.evaluation.trust_audit run --source csv
python -m src.evaluation.trust_audit replay
python -m unittest discover -s tests -p "test_trust_audit.py" -v
```

See [Trust Verification documentation](docs/trust_verification.md) for
definitions, PostgreSQL mode, the offline demo and limitations. This is
operational anomaly-decision replay, not LLM-response replay.

## Future Improvements

- Integration with real AI application telemetry
- OpenTelemetry instrumentation
- Dead-letter queue for invalid streaming events
- Longer forecasting history
- Authentication and role-based access control
- Cloud deployment and infrastructure automation
- Interactive Tableau workbook integration

## Author

Murali Dheekonda

Data Engineering | Data Science | AI Engineering

GitHub: https://github.com/Murali-Dheekonda
