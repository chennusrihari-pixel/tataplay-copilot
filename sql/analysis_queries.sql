-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_amount,
    COUNT(DISTINCT r.subscriber_id) AS subs
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2: Subscribers who have never had a successful recharge
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.churned
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.tenure_months, s.subscriber_id;

-- Q3: City ranking by total successful recharge spend
SELECT
    s.city,
    s.subscriber_id,
    ROUND(SUM(r.amount_inr), 2) AS total_spend,
    RANK() OVER (PARTITION BY s.city ORDER BY SUM(r.amount_inr) DESC) AS rnk
FROM subscribers s
JOIN recharges r ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'success'
GROUP BY s.city, s.subscriber_id
ORDER BY s.city, rnk;

-- Q4: Monthly running total of successful recharge revenue
WITH monthly_rev AS (
    SELECT
        strftime('%Y-%m', recharge_date) AS month,
        ROUND(SUM(amount_inr), 2) AS monthly_revenue
    FROM recharges
    WHERE status = 'success'
    GROUP BY strftime('%Y-%m', recharge_date)
)
SELECT
    month,
    monthly_revenue,
    ROUND(SUM(monthly_revenue) OVER (ORDER BY month), 2) AS running_total
FROM monthly_rev
ORDER BY month;