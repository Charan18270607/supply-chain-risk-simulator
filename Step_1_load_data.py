r"""
SUPPLY CHAIN RISK SIMULATOR
Step 1: Load & Clean — Online Retail II (CSV version)

FILE  : C:/Users/srich/OneDrive/Desktop/Project for deposco/online_retail_II.csv
OUTPUT DB  : C:/Users/srich/OneDrive/Desktop/Project for deposco/retail.db

"""

import pandas as pd
import numpy as np
import sqlite3
import os

# ── PATHS ─────────────────────────────────────────────────────────────────────
FOLDER   = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
RAW_FILE = os.path.join(FOLDER, "online_retail_II.csv")
DB_PATH  = os.path.join(FOLDER, "retail.db")

# ── STEP 1A: LOAD ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  SUPPLY CHAIN RISK SIMULATOR — STEP 1: LOAD & CLEAN")
print("=" * 65)
print("\n[1A] Loading CSV file...")
print("     (1M+ rows — takes about 10-20 seconds)")

# WHY dtype for Customer ID:
# Pandas reads it as float (13085.0) because some rows are blank (NaN).
# Keeping as string prevents losing leading zeros and makes null-checking clean.
df_raw = pd.read_csv(
    RAW_FILE,
    dtype={"Customer ID": str, "StockCode": str, "Invoice": str},
    encoding="utf-8",
    on_bad_lines="skip",
)

print(f"\n     Rows loaded  : {len(df_raw):>10,}")
print(f"     Columns      : {list(df_raw.columns)}")
print(f"     Date range   : {df_raw['InvoiceDate'].min()} → {df_raw['InvoiceDate'].max()}")
print(f"     Unique SKUs  : {df_raw['StockCode'].nunique():>10,}")
print(f"     Unique Custs : {df_raw['Customer ID'].nunique():>10,}")
print(f"     Countries    : {df_raw['Country'].nunique():>10,}")

# ── STEP 1B: DIAGNOSE ─────────────────────────────────────────────────────────
print("\n[1B] Diagnosing data quality issues...")

n = len(df_raw)
issues = [
    ("Cancelled invoices (start with C)",
        df_raw["Invoice"].str.startswith("C").sum()),
    ("Negative Quantity (returns)",
        (df_raw["Quantity"] < 0).sum()),
    ("Zero or negative Price",
        (df_raw["Price"] <= 0).sum()),
    ("Missing Customer ID",
        df_raw["Customer ID"].isnull().sum()),
    ("Non-product StockCode (letters only)",
        df_raw["StockCode"].str.match(r"^[A-Za-z]+$").sum()),
    ("Duplicate rows",
        df_raw.duplicated().sum()),
]

for label, count in issues:
    print(f"     {label:<48} {count:>8,}  ({count/n*100:.1f}%)")

# ── STEP 1C: CLEAN ────────────────────────────────────────────────────────────
print("\n[1C] Cleaning — every decision has a business reason...")

df    = df_raw.copy()
start = len(df)

# Clean 1: Remove cancelled invoices
# BUSINESS REASON: Invoices starting with "C" are credit notes = returns.
# Keeping them would make the model UNDERESTIMATE true demand → stockouts.
before = len(df)
df = df[~df["Invoice"].str.startswith("C")]
print(f"\n     [1] Cancelled invoices  : -{before - len(df):>7,} rows")
print(f"         Reason: Returns reduce apparent demand → causes stockouts")

# Clean 2: Remove negative quantities
# BUSINESS REASON: Physically impossible — can't sell negative units.
before = len(df)
df = df[df["Quantity"] > 0]
print(f"\n     [2] Negative quantity   : -{before - len(df):>7,} rows")
print(f"         Reason: Data errors — negative demand is impossible")

# Clean 3: Remove zero/negative prices
# BUSINESS REASON: Free samples or internal transfers — not real customer demand.
before = len(df)
df = df[df["Price"] > 0]
print(f"\n     [3] Zero/bad prices     : -{before - len(df):>7,} rows")
print(f"         Reason: Free samples skew demand counts without revenue")

# Clean 4: Remove non-product StockCodes (purely alphabetic)
# BUSINESS REASON: POST=postage, D=discount, M=manual — not forecastable products.
before = len(df)
df = df[~df["StockCode"].str.match(r"^[A-Za-z]+$")]
print(f"\n     [4] Non-product codes   : -{before - len(df):>7,} rows")
print(f"         Reason: Admin codes (POST, D, M) aren't physical inventory")

# Clean 5: Remove missing Customer IDs
# BUSINESS REASON: Anonymous transactions can't inform demand patterns.
before = len(df)
df = df[df["Customer ID"].notna()]
df = df[df["Customer ID"].str.strip() != ""]
print(f"\n     [5] Missing Customer ID : -{before - len(df):>7,} rows")
print(f"         Reason: No customer = no demand signal for forecasting")

# Clean 6: Remove exact duplicates
# BUSINESS REASON: System double-posts inflate demand artificially.
before = len(df)
df = df.drop_duplicates()
print(f"\n     [6] Duplicate rows      : -{before - len(df):>7,} rows")
print(f"         Reason: Double-posted rows inflate SKU demand counts")

# ── STEP 1D: ADD DERIVED COLUMNS ─────────────────────────────────────────────
print("\n[1D] Adding derived columns...")

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], dayfirst=False)
df["Revenue"]     = (df["Quantity"] * df["Price"]).round(2)
df["Year"]        = df["InvoiceDate"].dt.year
df["Month"]       = df["InvoiceDate"].dt.month
df["DayOfWeek"]   = df["InvoiceDate"].dt.dayofweek
df["YearMonth"]   = df["InvoiceDate"].dt.to_period("M").astype(str)

# WeekStart is the main time axis — one value per calendar week
# WHY WEEKLY: Daily is too noisy (batch orders cause artificial zero-days).
# Weekly smooths noise while keeping seasonal signal (Christmas spike etc.)
df["WeekStart"] = (
    df["InvoiceDate"]
    .dt.to_period("W")
    .apply(lambda r: r.start_time.strftime("%Y-%m-%d"))
)

df = df.rename(columns={"Customer ID": "CustomerID"})
df["Description"] = df["Description"].str.strip()

print(f"     Revenue, Year, Month, WeekStart columns added")

# ── STEP 1E: FINAL SUMMARY ────────────────────────────────────────────────────
total_removed = start - len(df)
print("\n" + "=" * 65)
print("  CLEAN DATA SUMMARY")
print("=" * 65)
print(f"     Original rows    : {start:>10,}")
print(f"     Total removed    : {total_removed:>10,}  ({total_removed/start*100:.1f}%)")
print(f"     Clean rows       : {len(df):>10,}  ({len(df)/start*100:.1f}% retained)")
print(f"     Date range       : {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
print(f"     Unique SKUs      : {df['StockCode'].nunique():>10,}")
print(f"     Unique Customers : {df['CustomerID'].nunique():>10,}")
print(f"     Total Revenue    : £{df['Revenue'].sum():>12,.0f}")
print(f"     Total Units Sold : {df['Quantity'].sum():>12,.0f}")

print(f"\n     Top 5 countries by revenue:")
top_c = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(5)
for c, v in top_c.items():
    print(f"       {c:<28} £{v:>10,.0f}  ({v/df['Revenue'].sum()*100:.1f}%)")

print(f"\n     Top 5 SKUs by units sold:")
top_s = (df.groupby(["StockCode","Description"])["Quantity"]
           .sum().sort_values(ascending=False).head(5))
for (sku, desc), qty in top_s.items():
    print(f"       {sku:<12} {desc[:30]:<30} {qty:>8,} units")

# ── STEP 1F: BUILD SQLITE DATABASE ───────────────────────────────────────────
print("\n[1F] Building SQLite database (retail.db)...")

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
conn = sqlite3.connect(DB_PATH)

# Table 1: transactions — cleaned fact table
df.to_sql("transactions", conn, if_exists="replace", index=False)
print(f"\n     'transactions'  : {len(df):,} rows saved")

# Table 2: weekly_demand — time series for XGBoost
# One row per SKU per week. This is what the ML model trains on.
weekly = (
    df.groupby(["StockCode", "Description", "WeekStart"])
      .agg(
          weekly_qty      = ("Quantity",   "sum"),
          weekly_revenue  = ("Revenue",    "sum"),
          num_invoices    = ("Invoice",    "nunique"),
          num_customers   = ("CustomerID", "nunique"),
      )
      .reset_index()
)
weekly.to_sql("weekly_demand", conn, if_exists="replace", index=False)
print(f"     'weekly_demand' : {len(weekly):,} rows saved")

# Table 3: sku_master — demand stats per product
# std_weekly_qty feeds directly into:  Safety Stock = z × std × sqrt(lead_time)
# cv_pct (coefficient of variation) tells us how unpredictable each SKU is
sku_stats = (
    weekly.groupby(["StockCode", "Description"])
          .agg(
              total_weeks        = ("WeekStart",    "count"),
              total_qty          = ("weekly_qty",   "sum"),
              mean_weekly_qty    = ("weekly_qty",   "mean"),
              std_weekly_qty     = ("weekly_qty",   "std"),
              median_weekly_qty  = ("weekly_qty",   "median"),
              max_weekly_qty     = ("weekly_qty",   "max"),
              total_revenue      = ("weekly_revenue","sum"),
          )
          .reset_index()
)
sku_stats["std_weekly_qty"] = sku_stats["std_weekly_qty"].fillna(0)
sku_stats["cv_pct"] = (
    sku_stats["std_weekly_qty"]
    / sku_stats["mean_weekly_qty"].replace(0, np.nan) * 100
).round(1).fillna(0)

# Keep SKUs with 12+ weeks — minimum for seasonal pattern detection
sku_stats = sku_stats[sku_stats["total_weeks"] >= 12].copy()
sku_stats.to_sql("sku_master", conn, if_exists="replace", index=False)
print(f"     'sku_master'    : {len(sku_stats):,} SKUs saved (≥12 weeks history)")

conn.commit()
conn.close()
print(f"\n     retail.db saved → {DB_PATH}")

# ── DONE ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 1 COMPLETE")
print("=" * 65)
