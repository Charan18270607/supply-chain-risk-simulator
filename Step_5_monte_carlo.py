"""
SUPPLY CHAIN RISK SIMULATOR
Step 5: Monte Carlo Simulation + Inventory Optimization
"""

import sqlite3
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

FOLDER  = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
DB_PATH = os.path.join(FOLDER, "retail.db")

# ── SIMULATION PARAMETERS ─────────────────────────────────────────────────────
N_SIMULATIONS  = 1000   # scenarios per SKU
SERVICE_LEVEL  = 0.95   # 95% — industry standard for non-critical goods
Z_SCORE        = 1.645  # z for 95% service level
ORDER_COST     = 50.0   # fixed cost per purchase order placed ($)
HOLDING_RATE   = 0.25   # 25% of unit cost per year to hold inventory
# Lead time assumptions (days) — in real deployment these come from supplier data
DEFAULT_LEAD_TIME = 14  # 2 weeks default
np.random.seed(42)

print("=" * 65)
print("  STEP 5: MONTE CARLO SIMULATION + INVENTORY OPTIMIZATION")
print("=" * 65)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("\n[5A] Loading SKU demand statistics...")
conn = sqlite3.connect(DB_PATH)
sku_master   = pd.read_sql("SELECT * FROM sku_master", conn)
transactions = pd.read_sql(
    "SELECT StockCode, Price FROM transactions GROUP BY StockCode", conn
)
conn.close()

# Estimate unit price per SKU (median price)
conn = sqlite3.connect(DB_PATH)
prices = pd.read_sql("""
    SELECT StockCode,
           ROUND(AVG(Price), 2) AS avg_price,
           ROUND(MIN(Price), 2) AS min_price
    FROM transactions
    GROUP BY StockCode
""", conn)
conn.close()

sku_data = sku_master.merge(prices, on="StockCode", how="left")
sku_data["avg_price"] = sku_data["avg_price"].fillna(2.0)

print(f"     {len(sku_data):,} SKUs loaded")
print(f"     Running {N_SIMULATIONS:,} simulations per SKU...")
print(f"     Target service level: {SERVICE_LEVEL*100:.0f}%")
print(f"     Lead time assumption: {DEFAULT_LEAD_TIME} days")

# ── MONTE CARLO SIMULATION ────────────────────────────────────────────────────
print("\n[5B] Running simulations...")
results = []
lead_time_weeks = DEFAULT_LEAD_TIME / 7  # convert days to weeks

for _, row in sku_data.iterrows():
    mu    = float(row["mean_weekly_qty"])
    sigma = float(row["std_weekly_qty"])
    mu    = max(mu, 0.1)   # avoid zero mean
    sigma = max(sigma, mu * 0.1)  # minimum 10% noise

    # ── Simulate 1,000 demand scenarios over lead time ──
    # Each scenario: draw ceil(lead_time_weeks) weekly demands, sum them
    weeks_in_lt = max(1, int(np.ceil(lead_time_weeks)))
    simulated   = np.sum(
        np.maximum(0, np.random.normal(mu, sigma, (N_SIMULATIONS, weeks_in_lt))),
        axis=1
    )

    # ── Current stock proxy = 4 weeks of average demand ──
    current_stock = mu * 4

    # ── Key risk metrics ──
    stockout_prob = float(np.mean(simulated > current_stock))
    p50_demand    = float(np.percentile(simulated, 50))
    p95_demand    = float(np.percentile(simulated, 95))
    expected_lt   = float(np.mean(simulated))

    # ── Safety Stock formula ──
    # z * sigma * sqrt(lead_time_weeks)
    # WHY: sigma * sqrt(L) = std of total demand over L weeks
    # (assuming independent weekly demands)
    # z = 1.645 covers 95% of the demand distribution
    safety_stock = Z_SCORE * sigma * np.sqrt(lead_time_weeks)

    # ── Optimal Reorder Point ──
    # = demand we expect during lead time + safety buffer
    reorder_point_opt = expected_lt + safety_stock

    # ── Current (naive) reorder point = just expected LT demand ──
    reorder_point_current = expected_lt  # no safety stock

    # ── EOQ: Economic Order Quantity ──
    # Minimizes total annual cost = ordering cost + holding cost
    # Formula: sqrt(2 * annual_demand * order_cost / holding_cost_per_unit)
    annual_demand    = mu * 52
    unit_price       = float(row["avg_price"])
    holding_cost_pu  = unit_price * HOLDING_RATE
    eoq = np.sqrt(
        (2 * annual_demand * ORDER_COST) / max(holding_cost_pu, 0.01)
    )

    # ── Annual cost comparison ──
    def annual_inventory_cost(safety_stock_val, order_qty):
        avg_inv  = safety_stock_val + order_qty / 2
        holding  = avg_inv * holding_cost_pu
        n_orders = annual_demand / max(order_qty, 1)
        ordering = n_orders * ORDER_COST
        return holding + ordering

    cost_current = annual_inventory_cost(0,            max(mu * 4, 1))
    cost_optimal = annual_inventory_cost(safety_stock, eoq)
    cost_saving  = max(0, cost_current - cost_optimal)

    # ── Risk tier ──
    if stockout_prob >= 0.50:
        risk = "CRITICAL"
    elif stockout_prob >= 0.25:
        risk = "HIGH"
    elif stockout_prob >= 0.10:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    results.append({
        "StockCode"             : row["StockCode"],
        "Description"           : row["Description"],
        "total_revenue"         : round(row["total_revenue"], 0),
        "mean_weekly_qty"       : round(mu, 1),
        "std_weekly_qty"        : round(sigma, 1),
        "cv_pct"                : round(row["cv_pct"], 1),
        "current_stock_proxy"   : round(current_stock, 0),
        "lead_time_days"        : DEFAULT_LEAD_TIME,
        "expected_lt_demand"    : round(expected_lt, 1),
        "p50_lt_demand"         : round(p50_demand, 1),
        "p95_lt_demand"         : round(p95_demand, 1),
        "stockout_probability"  : round(stockout_prob, 4),
        "stockout_prob_pct"     : round(stockout_prob * 100, 1),
        "safety_stock"          : round(safety_stock, 0),
        "reorder_point_current" : round(reorder_point_current, 0),
        "reorder_point_optimal" : round(reorder_point_opt, 0),
        "eoq"                   : round(eoq, 0),
        "annual_cost_current"   : round(cost_current, 2),
        "annual_cost_optimal"   : round(cost_optimal, 2),
        "annual_cost_saving"    : round(cost_saving, 2),
        "risk_tier"             : risk,
        "sim_distribution"      : simulated.tolist(),
    })

results_df = pd.DataFrame(results)
print(f"     Simulation complete for {len(results_df):,} SKUs")

# ── PORTFOLIO SUMMARY ─────────────────────────────────────────────────────────
print("\n[5C] Portfolio risk summary...")
print("\n" + "=" * 65)
print("  PORTFOLIO RISK OVERVIEW")
print("=" * 65)

risk_counts = results_df["risk_tier"].value_counts()
for tier in ["CRITICAL","HIGH","MEDIUM","LOW"]:
    count = risk_counts.get(tier, 0)
    pct   = count / len(results_df) * 100
    bar   = "█" * int(pct / 2)
    print(f"     {tier:<10} {count:>5,} SKUs  ({pct:>5.1f}%)  {bar}")

total_saving = results_df["annual_cost_saving"].sum()
avg_stockout = results_df["stockout_probability"].mean() * 100
critical_rev = results_df[results_df["risk_tier"]=="CRITICAL"]["total_revenue"].sum()

print(f"\n     Total SKUs analyzed        : {len(results_df):,}")
print(f"     Avg portfolio stockout prob: {avg_stockout:.1f}%")
print(f"     Revenue at CRITICAL risk   : £{critical_rev:,.0f}")
print(f"     Potential annual savings   : £{total_saving:,.0f}")

# ── TOP RISK SKUs ─────────────────────────────────────────────────────────────
print("\n[5D] Top 15 highest stockout risk SKUs (by revenue)...")
top_risk = (
    results_df[results_df["risk_tier"].isin(["CRITICAL","HIGH"])]
    .sort_values("total_revenue", ascending=False)
    .head(15)
)
cols = ["StockCode","Description","total_revenue","stockout_prob_pct",
        "reorder_point_current","reorder_point_optimal","eoq","risk_tier"]
print(f"\n{top_risk[cols].to_string(index=False)}")

# ── TOP SAVINGS OPPORTUNITIES ─────────────────────────────────────────────────
print("\n[5E] Top 10 cost saving opportunities...")
top_savings = results_df.sort_values("annual_cost_saving", ascending=False).head(10)
print(f"\n     {'SKU':<10} {'Description':<35} {'Current £':>10} {'Optimal £':>10} {'Saving £':>10}")
print(f"     {'-'*75}")
for _, r in top_savings.iterrows():
    print(f"     {r['StockCode']:<10} {r['Description'][:33]:<35} "
          f"{r['annual_cost_current']:>10,.0f} {r['annual_cost_optimal']:>10,.0f} "
          f"{r['annual_cost_saving']:>10,.0f}")

# ── SAVE TO DATABASE ──────────────────────────────────────────────────────────
print("\n[5F] Saving results to database...")
save_cols = [c for c in results_df.columns if c != "sim_distribution"]
conn = sqlite3.connect(DB_PATH)
results_df[save_cols].to_sql("monte_carlo_results", conn, if_exists="replace", index=False)

# Also save sim distributions as separate table for dashboard histograms
dist_rows = []
for _, row in results_df.iterrows():
    for val in row["sim_distribution"]:
        dist_rows.append({"StockCode": row["StockCode"], "sim_demand": round(val, 1)})
pd.DataFrame(dist_rows).to_sql("sim_distributions", conn, if_exists="replace", index=False)

conn.commit()
conn.close()
print(f"     Table 'monte_carlo_results' : {len(results_df):,} rows")
print(f"     Table 'sim_distributions'  : {len(dist_rows):,} rows (1,000 per SKU)")

print("\n" + "=" * 65)
print("  STEP 5 COMPLETE")
print("=" * 65)
print(f"""
  KEY OUTPUTS:
    {results_df[results_df['risk_tier']=='CRITICAL'].shape[0]} CRITICAL risk SKUs identified
    {results_df[results_df['risk_tier']=='HIGH'].shape[0]} HIGH risk SKUs identified
    £{total_saving:,.0f} potential annual savings from EOQ optimization
    Avg portfolio stockout probability: {avg_stockout:.1f}%
""")
