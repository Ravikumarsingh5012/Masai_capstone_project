-- name: monthly_churn_rate
SELECT
    m.month,
    COUNT(DISTINCT s.subscriber_id) AS active_subscribers,
    SUM(s.churned) AS churned_subscribers,
    ROUND(CAST(SUM(s.churned) AS REAL) / COUNT(DISTINCT s.subscriber_id) * 100, 2) AS churn_rate_pct
FROM monthly_usage m
LEFT JOIN subscribers s ON m.subscriber_id = s.subscriber_id
GROUP BY m.month
ORDER BY m.month;

-- name: ticket_urgency_by_channel
SELECT
    channel,
    priority AS urgency,
    COUNT(*) AS ticket_count,
    ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
FROM tickets
GROUP BY channel, priority
ORDER BY channel, ticket_count DESC;

-- name: agent_performance
SELECT
    agent_id,
    agent_name,
    hours_before,
    hours_after,
    ROUND(hours_after - hours_before, 2) AS performance_change
FROM agents
ORDER BY performance_change ASC;

-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5; -- offset 5 rows to skip first 5 rows

-- name: q02_plan_summary
SELECT
    s.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(CAST(SUM(s.churned) AS REAL) / COUNT(s.subscriber_id) * 100, 2) AS churn_rate_pct
FROM subscribers s
INNER JOIN plans p ON s.plan_id = p.plan_id
GROUP BY s.plan_id
ORDER BY s.plan_id ASC;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id ASC;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id ASC;

-- name: q05_set_operations
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM tickets WHERE category = 'billing'
        UNION ALL
        SELECT subscriber_id FROM tickets WHERE category = 'router'
    )) AS n_union_all,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM tickets WHERE category = 'billing'
        UNION
        SELECT subscriber_id FROM tickets WHERE category = 'router'
    )) AS n_union,
    (SELECT COUNT(*) FROM (
        SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
        INTERSECT
        SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
    )) AS n_intersect,
    (SELECT COUNT(*) FROM (
        SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
        EXCEPT
        SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_closed_tickets AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
subscriber_averages AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM billing_closed_tickets
    GROUP BY subscriber_id
),
overall_average AS (
    SELECT AVG(resolution_hours) AS overall_avg
    FROM billing_closed_tickets
)
SELECT
    sa.subscriber_id,
    sa.n_tickets,
    sa.avg_hours
FROM subscriber_averages sa, overall_average oa
WHERE sa.avg_hours > oa.overall_avg
ORDER BY sa.avg_hours DESC, sa.subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
WITH usage_with_lag AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS prev_month_data_gb,
        AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
    FROM monthly_usage
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    prev_month_data_gb AS usage_sep_gb,
    ROUND(((data_gb - prev_month_data_gb) / prev_month_data_gb) * 100, 2) AS usage_change_pct,
    ROUND(moving_avg, 2) AS usage_3m_avg_gb
FROM usage_with_lag
WHERE month = '2026-10'
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH t90 AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
hp_t90 AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
u_trend AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS prev_month_data_gb,
        AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
    FROM monthly_usage
),
u_trend_oct AS (
    SELECT
        subscriber_id,
        ROUND(((data_gb - prev_month_data_gb) / prev_month_data_gb) * 100, 2) AS usage_change_pct,
        ROUND(moving_avg, 2) AS usage_3m_avg_gb
    FROM u_trend
    WHERE month = '2026-10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    t.tickets_90d,
    ROUND(t.avg_resolution_hours, 2) AS avg_resolution_hours,
    hp.high_priority_tickets,
    ut.usage_change_pct,
    ut.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p ON s.plan_id = p.plan_id
LEFT JOIN t90 t ON s.subscriber_id = t.subscriber_id
LEFT JOIN hp_t90 hp ON s.subscriber_id = hp.subscriber_id
LEFT JOIN u_trend_oct ut ON s.subscriber_id = ut.subscriber_id
ORDER BY s.subscriber_id ASC;
