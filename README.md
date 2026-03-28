# 📦 Supply Chain Risk Simulator

> **Omnichannel Demand Forecasting, Monte Carlo Simulation & Inventory Optimization**  
> Built on real UK wholesale retail data (Online Retail II, UCI / Kaggle)

---

## 🎯 Business Problem

Retail and wholesale businesses lose billions annually from two inventory failures:

- **Stockouts** — lost sales when demand exceeds available stock during supplier lead time
- **Overstock** — capital tied up in slow-moving goods with high holding costs

Most businesses rely on static reorder points that ignore **demand uncertainty**. This project quantifies that uncertainty and computes the mathematically optimal inventory policy for every SKU in the portfolio.

---

## 💡 Key Results

| Metric | Value |
|--------|-------|
| Dataset | 1,067,371 raw transactions → 776,871 cleaned |
| SKUs analyzed | 3,701 |
| CRITICAL / HIGH risk SKUs | 550 (14.9% of portfolio) |
| Avg portfolio stockout probability | 13.2% |
| Potential annual savings (EOQ optimization) | **£1,268,210** |
| Monte Carlo simulations | 1,000 per SKU × 3,701 SKUs = 3.7M scenarios |
| Revenue at CRITICAL risk | £141,629 |

---

## 🏗️ Architecture

```
Raw CSV (1M+ rows)
    │
    ▼
Step 1: Data Cleaning          → retail.db (transactions, weekly_demand, sku_master)
    │   Remove returns, cancellations, admin codes, zero-price rows
    │
    ▼
Step 2: SQL Analysis           → 6 business insight queries
    │   Window functions (LAG, AVG OVER PARTITION BY), CTEs, aggregations
    │
    ▼
Step 3: Feature Engineering    → 21 features per SKU-week
    │   Lag features, rolling averages, calendar flags, SKU profile stats
    │   Critical: shift(1) before rolling → prevents data leakage
    │
    ▼
Step 4: XGBoost Forecasting    → model.pkl
    │   3-way SKU segmentation: Stable / Volatile / Intermittent
    │   Stable SKUs (cv ≤ 100%): XGBoost demand forecasting
    │   Volatile + Intermittent: directly to Monte Carlo
    │
    ▼
Step 5: Monte Carlo Simulation → monte_carlo_results (3,701 rows)
    │   1,000 demand scenarios per SKU over 14-day lead time
    │   Outputs: stockout probability, safety stock, optimal ROP, EOQ
    │
    ▼
Step 6: Streamlit Dashboard    → 4 interactive pages
        Executive Summary | Stockout Risk | Forecasting | Optimization
```

---

## 📊 Methodology

### Data Cleaning (Step 1)
Removed 290,500 rows (27.2%) with explicit business justification for each:

| Issue | Rows Removed | Business Reason |
|-------|-------------|-----------------|
| Cancelled invoices (C-prefix) | 19,494 | Credit notes = returns, underestimate demand |
| Negative quantities | 3,457 | Physically impossible demand |
| Zero/negative prices | 2,750 | Free samples, not real demand |
| Non-product StockCodes | 4,313 | Admin codes (POST, D, M) not forecastable |
| Missing Customer ID | 234,425 | Anonymous = no demand signal |
| Duplicates | 26,061 | Double-posted rows inflate counts |

### SKU Segmentation (Step 4)
Portfolio segmented by Coefficient of Variation (CV = std/mean × 100%):

| Segment | CV Range | Count | Treatment |
|---------|----------|-------|-----------|
| Stable | ≤ 100% | 1,167 | XGBoost forecasting |
| Volatile | 100–200% | 1,708 | Monte Carlo simulation |
| Intermittent | > 200% | 474 | Monte Carlo (empirical distribution) |

**Why segment?** B2B wholesale demand is driven by bulk orders. SKUs with cv > 100% have std > mean — no time-series model reliably predicts when the next bulk order arrives. This is how enterprise supply chain systems (SAP, Oracle) handle demand variability.

### Monte Carlo Simulation (Step 5)
For each SKU:
1. Fit demand distribution: Normal(μ, σ) from 2 years of weekly history
2. Simulate 1,000 demand paths over 14-day lead time window
3. Compute: `stockout_prob = P(simulated_demand > current_stock)`
4. Set safety stock: `z × σ × √(lead_time_weeks)` where z=1.645 for 95% SL

### Inventory Optimization (Step 5)
**Safety Stock** = 1.645 × σ_weekly × √2 (2-week lead time)

**EOQ** = √(2DS/H)  
- D = annual demand, S = £50 order cost, H = unit_price × 25% holding rate

**Optimal Reorder Point** = Expected lead-time demand + Safety Stock

---

## 🗂️ Project Structure

```
supply-chain-risk-simulator/
├── Step_1_load_data.py          # Data cleaning + SQLite database build
├── Step_2_sql_analysis.py       # SQL business insights (window functions, CTEs)
├── Step_3_feature_engineering.py # 21 ML features with leakage prevention
├── Step_4_xgboost_model.py      # XGBoost training + SKU segmentation
├── Step_5_monte_carlo.py        # Monte Carlo simulation + EOQ optimization
├── Step_6_dashboard.py          # Streamlit interactive dashboard
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/supply-chain-risk-simulator
cd supply-chain-risk-simulator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download data
# Get online_retail_II.csv from:
# https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci
# Place it in the project folder and update the FOLDER path in each script

# 4. Run pipeline in order
python Step_1_load_data.py
python Step_2_sql_analysis.py
python Step_3_feature_engineering.py
python Step_4_xgboost_model.py
python Step_5_monte_carlo.py

# 5. Launch dashboard
python -m streamlit run Step_6_dashboard.py
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Storage | SQLite, Pandas |
| SQL Analytics | Window Functions, CTEs, JOINs |
| Feature Engineering | Lag features, rolling stats, calendar flags |
| ML Forecasting | XGBoost, Scikit-learn, NumPy |
| Simulation | NumPy Monte Carlo, Normal distribution |
| Optimization | EOQ formula, z-score safety stock |
| Visualization | Plotly, Streamlit |
| Version Control | Git, GitHub |

---

## 💼 Business Context

This project simulates the R&D and analytics work at **supply chain software companies** building demand planning and inventory optimization modules for omnichannel retailers. Key real-world applications:

- **WMS/OMS platforms**: Embedded reorder recommendations inside warehouse management systems
- **Demand planning modules**: ML-driven forecasts surfaced to supply chain planners
- **Risk dashboards**: Executive visibility into portfolio-level stockout exposure
- **Inventory policy optimization**: EOQ-based order quantity recommendations

---

## 👤 Author

**Sricharan Nallan Chakravarthula**  
MS Applied Statistics & Data Science — UT Arlington (GPA 4.0)  
IT & Big Data Analytics Intern — American College of Emergency Physicians  
[LinkedIn](https://linkedin.com/in/sricharan-nallan-chakravarthula770bb71b5)
