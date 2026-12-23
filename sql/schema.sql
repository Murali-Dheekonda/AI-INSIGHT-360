CREATE TABLE IF NOT EXISTS dim_agents (
    agent_id VARCHAR(50) PRIMARY KEY,
    agent_name VARCHAR(100) NOT NULL,
    domain VARCHAR(50) NOT NULL,
    owner_team VARCHAR(100),
    sla_latency_ms INT DEFAULT 2500,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dim_models (
    model_id VARCHAR(50) PRIMARY KEY,
    provider VARCHAR(50) NOT NULL,
    input_cost_per_1k_gbp NUMERIC(10, 6) NOT NULL,
    output_cost_per_1k_gbp NUMERIC(10, 6) NOT NULL,
    max_context_tokens INT
);

CREATE TABLE IF NOT EXISTS fact_traces (
    trace_id UUID PRIMARY KEY,
    agent_id VARCHAR(50) REFERENCES dim_agents(agent_id),
    session_id VARCHAR(100),
    start_time TIMESTAMPTZ NOT NULL,
    total_latency_ms INT NOT NULL,
    status VARCHAR(20) NOT NULL,
    task_completed BOOLEAN DEFAULT TRUE,
    error_code VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS fact_spans (
    span_id UUID PRIMARY KEY,
    trace_id UUID REFERENCES fact_traces(trace_id) ON DELETE CASCADE,
    model_id VARCHAR(50) REFERENCES dim_models(model_id),
    span_type VARCHAR(30) NOT NULL,
    input_tokens INT DEFAULT 0,
    output_tokens INT DEFAULT 0,
    cost_gbp NUMERIC(10, 6) DEFAULT 0,
    latency_ms INT NOT NULL,
    error_code VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS fact_evaluations (
    eval_id UUID PRIMARY KEY,
    trace_id UUID REFERENCES fact_traces(trace_id) ON DELETE CASCADE,
    evaluator_version VARCHAR(30) NOT NULL,
    groundedness_score NUMERIC(5, 4),
    relevance_score NUMERIC(5, 4),
    context_recall NUMERIC(5, 4),
    hallucination_flag BOOLEAN DEFAULT FALSE,
    evaluated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_start_time ON fact_traces(start_time);
CREATE INDEX IF NOT EXISTS idx_traces_agent_id ON fact_traces(agent_id);
CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON fact_spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_model_id ON fact_spans(model_id);
CREATE INDEX IF NOT EXISTS idx_evals_trace_id ON fact_evaluations(trace_id);

CREATE OR REPLACE VIEW vw_tableau_trace_overview AS
SELECT
    t.trace_id,
    t.start_time,
    DATE_TRUNC('day', t.start_time) AS trace_date,
    a.agent_name,
    a.domain,
    a.sla_latency_ms,
    t.total_latency_ms,
    (t.total_latency_ms > a.sla_latency_ms) AS sla_breached,
    t.status,
    t.task_completed,
    s.model_id,
    m.provider,
    COALESCE(s.input_tokens, 0) AS total_input_tokens,
    COALESCE(s.output_tokens, 0) AS total_output_tokens,
    COALESCE(s.cost_gbp, 0) AS total_cost_gbp,
    e.groundedness_score,
    e.relevance_score,
    e.hallucination_flag
FROM fact_traces t
JOIN dim_agents a ON t.agent_id = a.agent_id
LEFT JOIN (
    SELECT
        trace_id,
        MAX(model_id) AS model_id,
        SUM(input_tokens) AS input_tokens,
        SUM(output_tokens) AS output_tokens,
        SUM(cost_gbp) AS cost_gbp
    FROM fact_spans
    GROUP BY trace_id
) s ON t.trace_id = s.trace_id
LEFT JOIN dim_models m ON s.model_id = m.model_id
LEFT JOIN fact_evaluations e ON t.trace_id = e.trace_id;
