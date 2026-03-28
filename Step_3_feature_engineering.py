"""
SUPPLY CHAIN RISK SIMULATOR
Step 3: Feature Engineering for XGBoost Demand Forecasting
"""

import sqlite3
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

FOLDER  = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
DB_PATH = os.path.join(FOLDER, "retail.db")

print("=" * 65)
print("  STEP 3: FEATURE ENGINEERING FOR XGBOOST")
print("=" * 65)

# ── LOAD WEEKLY DEMAND ────────────────────────────────────────────────────────
print("\n[3A] Loading weekly demand data...")
conn = sqlite3.connect(DB_PATH)
weekly = pd.read_sql(
    "SELECT * FROM weekly_demand ORDER BY StockCode, WeekStart", conn
)
sku_master = pd.read_sql("SELECT * FROM sku_master", conn)
conn.close()

weekly["WeekStart"] = pd.to_datetime(weekly["WeekStart"])
print(f"     Loaded {len(weekly):,} SKU-week rows for {weekly['StockCode'].nunique():,} SKUs")

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
print("\n[3B] Engineering features...")
df = weekly.copy()
df = df.sort_values(["StockCode", "WeekStart"]).reset_index(drop=True)

# ── Calendar features ─────────────────────────────────────────────────────────
df["week_of_year"] = df["WeekStart"].dt.isocalendar().week.astype(int)
df["month"]        = df["WeekStart"].dt.month
df["quarter"]      = df["WeekStart"].dt.quarter
df["year"]         = df["WeekStart"].dt.year
df["is_q4"]        = (df["quarter"] == 4).astype(int)
df["is_nov_dec"]   = (df["month"].isin([11, 12])).astype(int)
df["is_jan"]       = (df["month"] == 1).astype(int)  # post-holiday dip

# ── Trend feature ─────────────────────────────────────────────────────────────
df["week_index"] = df.groupby("StockCode").cumcount()

# ── Lag features ─────────────────────────────────────────────────────────────
for lag in [1, 2, 4, 8, 12, 52]:
    col = f"lag_{lag}w"
    df[col] = df.groupby("StockCode")["weekly_qty"].shift(lag)

# ── Rolling statistics ────────────────────────────────────────────────────────
df["rolling_4w_mean"]  = (
    df.groupby("StockCode")["weekly_qty"]
      .transform(lambda x: x.shift(1).rolling(4,  min_periods=2).mean())
)
df["rolling_8w_mean"]  = (
    df.groupby("StockCode")["weekly_qty"]
      .transform(lambda x: x.shift(1).rolling(8,  min_periods=4).mean())
)
df["rolling_4w_std"]   = (
    df.groupby("StockCode")["weekly_qty"]
      .transform(lambda x: x.shift(1).rolling(4,  min_periods=2).std().fillna(0))
)
df["rolling_12w_mean"] = (
    df.groupby("StockCode")["weekly_qty"]
      .transform(lambda x: x.shift(1).rolling(12, min_periods=6).mean())
)

# ── Merge in SKU-level stats from sku_master ──────────────────────────────────
sku_features = sku_master[[
    "StockCode", "mean_weekly_qty", "std_weekly_qty",
    "cv_pct", "total_revenue"
]].rename(columns={
    "mean_weekly_qty" : "sku_overall_mean",
    "std_weekly_qty"  : "sku_overall_std",
    "cv_pct"          : "sku_cv_pct",
    "total_revenue"   : "sku_total_revenue",
})
df = df.merge(sku_features, on="StockCode", how="left")

# ── Drop rows with NaN features ───────────────────────────────────────────────
FEATURE_COLS = [
    "week_of_year", "month", "quarter", "year",
    "week_index", "is_q4", "is_nov_dec", "is_jan",
    "lag_1w", "lag_2w", "lag_4w", "lag_8w", "lag_12w",
    "rolling_4w_mean", "rolling_8w_mean", "rolling_4w_std", "rolling_12w_mean",
    "sku_overall_mean", "sku_overall_std", "sku_cv_pct", "sku_total_revenue",
]
TARGET_COL = "weekly_qty"

df_model = df.dropna(subset=FEATURE_COLS).copy()
df_model = df_model.reset_index(drop=True)

print(f"\n[3C] Feature engineering complete:")
print(f"     Total rows before dropping NaN : {len(df):,}")
print(f"     Rows with complete features    : {len(df_model):,}")
print(f"     Rows dropped (lag warmup)      : {len(df) - len(df_model):,}")
print(f"     Number of features             : {len(FEATURE_COLS)}")
print(f"\n     Feature list:")
for i, f in enumerate(FEATURE_COLS, 1):
    print(f"       {i:>2}. {f}")

# ── TRAIN / TEST SPLIT ────────────────────────────────────────────────────────
print("\n[3D] Creating train/test split...")
print("""
     WHY TIME-BASED SPLIT (not random):
     In time series, the future must not leak into training.
     A random split would let the model train on "next week"
     and predict "last week" — that's cheating.
     We train on all data up to a cutoff date,
     then test on the 12 weeks AFTER that cutoff.
     This simulates real deployment: train on history, predict future.
""")

# Find cutoff: last 12 weeks of data = test set
all_weeks  = sorted(df_model["WeekStart"].unique())
cutoff     = all_weeks[-13]   # 12 weeks before the last week
train_mask = df_model["WeekStart"] <= cutoff
test_mask  = df_model["WeekStart"] >  cutoff

train = df_model[train_mask].copy()
test  = df_model[test_mask].copy()

print(f"     Train: {len(train):,} rows | {train['WeekStart'].min().date()} → {train['WeekStart'].max().date()}")
print(f"     Test : {len(test):,} rows  | {test['WeekStart'].min().date()} → {test['WeekStart'].max().date()}")
print(f"     Test covers {test['StockCode'].nunique():,} SKUs over 12 weeks")

# ── SAVE FEATURE TABLE ────────────────────────────────────────────────────────
print("\n[3E] Saving feature table to database...")
conn = sqlite3.connect(DB_PATH)
df_model.to_sql("features", conn, if_exists="replace", index=False)
conn.commit()
conn.close()
print(f"     Table 'features' saved: {len(df_model):,} rows, {len(FEATURE_COLS)} feature columns")

# ── QUICK FEATURE CORRELATION CHECK ──────────────────────────────────────────
print("\n[3F] Feature correlation with target (weekly_qty)...")
print("     Higher = stronger predictor of demand:")
corr = df_model[FEATURE_COLS + [TARGET_COL]].corr()[TARGET_COL]\
         .drop(TARGET_COL).abs().sort_values(ascending=False)
for feat, val in corr.head(10).items():
    bar = "█" * int(val * 30)
    print(f"     {feat:<22} {val:.3f}  {bar}")

# ── DONE ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 3 COMPLETE")
print("=" * 65)