
-- Synthetic reference data for automated CI testing.
-- These prices are test fixtures, not live model prices.

INSERT INTO dim_agents (
    agent_id,
    agent_name,
    domain,
    owner_team,
    sla_latency_ms,
    is_active
)
VALUES (
    'ag-support',
    'Customer Support Copilot',
    'Customer Support',
    'CI Test Team',
    2500,
    TRUE
)
ON CONFLICT (agent_id) DO NOTHING;


INSERT INTO dim_models (
    model_id,
    provider,
    input_cost_per_1k_gbp,
    output_cost_per_1k_gbp,
    max_context_tokens
)
VALUES (
    'gpt-4o',
    'OpenAI',
    0.002,
    0.008,
    128000
)
ON CONFLICT (model_id) DO NOTHING;
