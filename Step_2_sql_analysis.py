"""
SUPPLY CHAIN RISK SIMULATOR
Step 2: SQL Analysis — Business Insights from Clean Data
"""

import sqlite3
import pandas as pd
import os

FOLDER  = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
DB_PATH = os.path.join(FOLDER, "retail.db")

conn = sqlite3.connect(DB_PATH)

print("=" * 65)
print("  STEP 2: SQL ANALYSIS — BUSINESS INSIGHTS")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 1: Revenue & Volume by Country (simple aggregation)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Q1] Revenue and volume by country")
print("-" * 65)

q1 = """
SELECT
    Country,
    COUNT(DISTINCT Invoice)          AS num_orders,
    COUNT(DISTINCT CustomerID)       AS num_customers,
    SUM(Quantity)                    AS total_units,
    ROUND(SUM(Revenue), 0)           AS total_revenue,
    ROUND(SUM(Revenue) * 100.0 /
        SUM(SUM(Revenue)) OVER (), 1) AS revenue_share_pct
FROM transactions
GROUP BY Country
ORDER BY total_revenue DESC
LIMIT 8;
"""
df_q1 = pd.read_sql(q1, conn)
print(df_q1.to_string(index=False))
print("\n  INSIGHT: UK = 83.7% of revenue. UK holiday calendar drives")
print("  our biggest demand spikes — Christmas, Valentine's, Easter.")

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 2: Top 20 SKUs by Revenue with demand variability
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[Q2] Top 20 SKUs: revenue + demand variability")
print("-" * 65)

q2 = """
SELECT
    t.StockCode,
    t.Description,
    ROUND(SUM(t.Revenue), 0)             AS total_revenue,
    SUM(t.Quantity)                      AS total_units,
    COUNT(DISTINCT t.Invoice)            AS num_orders,
    ROUND(s.mean_weekly_qty, 1)          AS mean_weekly_qty,
    ROUND(s.std_weekly_qty,  1)          AS std_weekly_qty,
    ROUND(s.cv_pct, 1)                   AS cv_pct,
    CASE
        WHEN s.cv_pct > 100 THEN 'VERY HIGH RISK'
        WHEN s.cv_pct >  60 THEN 'HIGH RISK'
        WHEN s.cv_pct >  30 THEN 'MEDIUM RISK'
        ELSE                     'LOW RISK'
    END                                  AS demand_risk
FROM transactions t
JOIN sku_master s ON t.StockCode = s.StockCode
GROUP BY t.StockCode, t.Description
ORDER BY total_revenue DESC
LIMIT 20;
"""
df_q2 = pd.read_sql(q2, conn)
print(df_q2.to_string(index=False))
print("\n  INSIGHT: cv_pct = std/mean × 100. Higher = more unpredictable.")
print("  HIGH RISK SKUs need more safety stock to avoid stockouts.")
print("  This table directly feeds our Monte Carlo prioritization.")

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 3: Monthly demand trend with MoM growth (Window Function)
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[Q3] Monthly demand trend — MoM growth (window function: LAG)")
print("-" * 65)

q3 = """
WITH monthly AS (
    SELECT
        YearMonth,
        SUM(Quantity)          AS total_units,
        ROUND(SUM(Revenue), 0) AS total_revenue,
        COUNT(DISTINCT Invoice) AS num_orders
    FROM transactions
    GROUP BY YearMonth
)
SELECT
    YearMonth,
    total_units,
    total_revenue,
    num_orders,
    ROUND(
        (total_units - LAG(total_units) OVER (ORDER BY YearMonth))
        * 100.0
        / NULLIF(LAG(total_units) OVER (ORDER BY YearMonth), 0)
    , 1) AS mom_growth_pct
FROM monthly
ORDER BY YearMonth;
"""
df_q3 = pd.read_sql(q3, conn)
print(df_q3.to_string(index=False))
print("\n  INSIGHT: LAG() window function compares each month to the prior.")
print("  November/December show the biggest positive spikes.")
print("  This seasonality pattern is exactly what XGBoost will learn.")

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 4: Weekly demand with 4-week rolling average per top SKU
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[Q4] Rolling 4-week average demand — top SKU (window function: AVG OVER)")
print("-" * 65)

q4 = """
SELECT
    sku_id,
    WeekStart,
    weekly_qty,
    ROUND(AVG(weekly_qty) OVER (
        PARTITION BY sku_id
        ORDER BY WeekStart
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ), 1)  AS rolling_4w_avg,
    ROUND(weekly_qty - AVG(weekly_qty) OVER (
        PARTITION BY sku_id
        ORDER BY WeekStart
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ), 1)  AS deviation_from_avg
FROM (
    SELECT
        StockCode AS sku_id,
        WeekStart,
        weekly_qty
    FROM weekly_demand
    WHERE StockCode = (
        SELECT StockCode FROM sku_master
        ORDER BY total_revenue DESC LIMIT 1
    )
)
ORDER BY WeekStart
LIMIT 30;
"""
df_q4 = pd.read_sql(q4, conn)
print(df_q4.to_string(index=False))
print("\n  INSIGHT: Rolling avg smooths week-to-week noise.")
print("  'deviation_from_avg' shows weeks of unusual demand —")
print("  spikes = promotions or seasonality, drops = supply issues.")
print("  This EXACT rolling_4w_avg becomes a feature in XGBoost.")

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 5: Demand volatility ranking — which SKUs need safety stock most?
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[Q5] Top 20 most volatile SKUs — Monte Carlo priority list")
print("-" * 65)

q5 = """
SELECT
    StockCode,
    Description,
    ROUND(total_revenue, 0)      AS total_revenue,
    ROUND(mean_weekly_qty, 1)    AS mean_wkly_demand,
    ROUND(std_weekly_qty,  1)    AS std_wkly_demand,
    ROUND(cv_pct, 1)             AS cv_pct,
    total_weeks,
    CASE
        WHEN cv_pct > 100 THEN 'VERY HIGH'
        WHEN cv_pct >  60 THEN 'HIGH'
        WHEN cv_pct >  30 THEN 'MEDIUM'
        ELSE                   'LOW'
    END AS volatility_tier
FROM sku_master
WHERE total_revenue > 1000        -- only commercially significant SKUs
ORDER BY cv_pct DESC
LIMIT 20;
"""
df_q5 = pd.read_sql(q5, conn)
print(df_q5.to_string(index=False))
print("\n  INSIGHT: cv_pct > 100 means std > mean — extremely lumpy demand.")
print("  These SKUs CANNOT be managed with a fixed reorder point.")
print("  They need Monte Carlo simulation to quantify real stockout risk.")

# ─────────────────────────────────────────────────────────────────────────────
# QUERY 6: Customer purchase frequency — repeat buyer analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[Q6] Customer purchase frequency segmentation")
print("-" * 65)

q6 = """
WITH customer_orders AS (
    SELECT
        CustomerID,
        COUNT(DISTINCT Invoice) AS num_orders,
        ROUND(SUM(Revenue), 0)  AS total_spent,
        COUNT(DISTINCT StockCode) AS unique_skus_bought
    FROM transactions
    GROUP BY CustomerID
)
SELECT
    CASE
        WHEN num_orders >= 20 THEN '5. VIP (20+ orders)'
        WHEN num_orders >= 10 THEN '4. Loyal (10-19)'
        WHEN num_orders >=  5 THEN '3. Regular (5-9)'
        WHEN num_orders >=  2 THEN '2. Occasional (2-4)'
        ELSE                       '1. One-time'
    END                             AS customer_segment,
    COUNT(*)                        AS num_customers,
    ROUND(AVG(total_spent), 0)      AS avg_spend,
    ROUND(AVG(unique_skus_bought),1) AS avg_skus_per_customer
FROM customer_orders
GROUP BY customer_segment
ORDER BY customer_segment DESC;
"""
df_q6 = pd.read_sql(q6, conn)
print(df_q6.to_string(index=False))
print("\n  INSIGHT: VIP customers place 20+ orders — they're wholesale")
print("  buyers ordering regularly. Their predictable patterns anchor")
print("  our demand forecast. One-time buyers add noise.")

conn.close()

# ── DONE ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 2 COMPLETE")
print("=" * 65)
