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
