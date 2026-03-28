"""
SUPPLY CHAIN RISK SIMULATOR
Step 4 (Final): XGBoost on Stable SKUs Only
"""

import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

FOLDER     = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
DB_PATH    = os.path.join(FOLDER, "retail.db")
MODEL_PATH = os.path.join(FOLDER, "model.pkl")

FEATURE_COLS = [
    "week_of_year", "month", "quarter", "year",
    "week_index", "is_q4", "is_nov_dec", "is_jan",
    "lag_1w", "lag_2w", "lag_4w", "lag_8w", "lag_12w",
    "rolling_4w_mean", "rolling_8w_mean", "rolling_4w_std", "rolling_12w_mean",
    "sku_overall_mean", "sku_overall_std", "sku_cv_pct", "sku_total_revenue",
]
TARGET        = "weekly_qty"
CV_THRESHOLD  = 100
MIN_WEEKS     = 20
OUTLIER_PCT   = 99

print("=" * 65)
print("  STEP 4 (FINAL): XGBOOST ON STABLE SKUs")
print("=" * 65)

# ── LOAD ──────────────────────────────────────────────────────────────────────
print("\n[4A] Loading and segmenting SKU portfolio...")
conn       = sqlite3.connect(DB_PATH)
df         = pd.read_sql("SELECT * FROM features ORDER BY StockCode, WeekStart", conn)
sku_master = pd.read_sql("SELECT * FROM sku_master", conn)
conn.close()

df["WeekStart"] = pd.to_datetime(df["WeekStart"])

stable       = sku_master[(sku_master["cv_pct"] <= CV_THRESHOLD) &
                           (sku_master["total_weeks"] >= MIN_WEEKS)]["StockCode"].tolist()
volatile     = sku_master[(sku_master["cv_pct"] > CV_THRESHOLD) &
                           (sku_master["cv_pct"] <= 200)]["StockCode"].tolist()
intermittent = sku_master[sku_master["cv_pct"] > 200]["StockCode"].tolist()

print(f"\n     Total SKUs              : {len(sku_master):,}")
print(f"     Stable      (cv <= 100%): {len(stable):,}  -> XGBoost")
print(f"     Volatile    (100-200%)  : {len(volatile):,}  -> Monte Carlo")
print(f"     Intermittent (cv > 200%): {len(intermittent):,}  -> Monte Carlo")

# ── OUTLIER CAPPING ───────────────────────────────────────────────────────────
print(f"\n[4B] Capping weekly_qty at {OUTLIER_PCT}th percentile per SKU...")
df_stable = df[df["StockCode"].isin(stable)].copy()
caps      = (df_stable.groupby("StockCode")["weekly_qty"]
               .quantile(OUTLIER_PCT / 100).rename("cap").reset_index())
df_stable = df_stable.merge(caps, on="StockCode", how="left")
n_capped  = (df_stable["weekly_qty"] > df_stable["cap"]).sum()
df_stable["weekly_qty"] = df_stable[["weekly_qty","cap"]].min(axis=1)

# Recompute lag/rolling after capping
for lag in [1, 2, 4, 8, 12]:
    df_stable[f"lag_{lag}w"] = df_stable.groupby("StockCode")["weekly_qty"].shift(lag)
for win in [4, 8, 12]:
    df_stable[f"rolling_{win}w_mean"] = (
        df_stable.groupby("StockCode")["weekly_qty"]
                 .transform(lambda x: x.shift(1).rolling(win, min_periods=2).mean())
    )
df_stable["rolling_4w_std"] = (
    df_stable.groupby("StockCode")["weekly_qty"]
             .transform(lambda x: x.shift(1).rolling(4, min_periods=2).std().fillna(0))
)
df_stable = df_stable.dropna(subset=FEATURE_COLS).copy()

print(f"     Rows capped         : {n_capped:,}")
print(f"     Rows after cleaning : {len(df_stable):,} | {df_stable['StockCode'].nunique():,} SKUs")

# ── TRAIN / TEST ──────────────────────────────────────────────────────────────
all_weeks = sorted(df_stable["WeekStart"].unique())
cutoff    = all_weeks[-13]
train     = df_stable[df_stable["WeekStart"] <= cutoff]
test      = df_stable[df_stable["WeekStart"] >  cutoff]

X_train, y_train = train[FEATURE_COLS], train["weekly_qty"]
X_test,  y_test  = test[FEATURE_COLS],  test["weekly_qty"]

print(f"\n     Train : {len(train):,} rows")
print(f"     Test  : {len(test):,} rows | {test['StockCode'].nunique():,} SKUs")

# ── TRAIN MODELS ──────────────────────────────────────────────────────────────
print("\n[4C] Training Linear Regression baseline...")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = np.maximum(0, lr.predict(X_test))

print("\n[4D] Training XGBoost...")
xgb = XGBRegressor(
    n_estimators=500, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
    random_state=42, verbosity=0, n_jobs=-1,
)
xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
xgb_preds = np.maximum(0, xgb.predict(X_test))

# ── METRICS ───────────────────────────────────────────────────────────────────
def mape(y_true, y_pred):
    mask = np.array(y_true) > 0
    yt, yp = np.array(y_true)[mask], np.array(y_pred)[mask]
    return np.mean(np.abs((yt - yp) / yt)) * 100

print("\n[4E] Results...")
metrics = {
    "Linear Regression": {
        "MAE" : round(mean_absolute_error(y_test, lr_preds), 1),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, lr_preds)), 1),
        "MAPE": round(mape(y_test.values, lr_preds), 1),
    },
    "XGBoost": {
        "MAE" : round(mean_absolute_error(y_test, xgb_preds), 1),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, xgb_preds)), 1),
        "MAPE": round(mape(y_test.values, xgb_preds), 1),
    },
}

print(f"\n     {'Model':<22} {'MAE':>8} {'RMSE':>8} {'MAPE':>8}")
print(f"     {'-'*50}")
for name, m in metrics.items():
    tag = "  <- our model" if name == "XGBoost" else ""
    print(f"     {name:<22} {m['MAE']:>8} {m['RMSE']:>8} {m['MAPE']:>7}%{tag}")

xgb_mape    = metrics["XGBoost"]["MAPE"]
lr_mape     = metrics["Linear Regression"]["MAPE"]
improvement = round((lr_mape - xgb_mape) / lr_mape * 100, 1)
print(f"\n     XGBoost vs baseline: {improvement:+.1f}%")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────────────────
print("\n[4F] Feature importance...")
fi = pd.DataFrame({
    "feature": FEATURE_COLS, "importance": xgb.feature_importances_
}).sort_values("importance", ascending=False).reset_index(drop=True)

print(f"\n     {'Rank':<5} {'Feature':<22} {'Importance':>12}  Bar")
print(f"     {'-'*58}")
for i, row in fi.iterrows():
    bar = "X" * int(row["importance"] * 200)
    print(f"     {i+1:<5} {row['feature']:<22} {row['importance']:>12.4f}  {bar}")

# ── SAVE ──────────────────────────────────────────────────────────────────────
print("\n[4G] Saving model and segmentation...")
with open(MODEL_PATH, "wb") as f:
    pickle.dump({
        "xgb": xgb, "lr": lr, "metrics": metrics,
        "feature_importance": fi,
        "stable_skus": stable,
        "volatile_skus": volatile,
        "intermittent_skus": intermittent,
    }, f)

conn = sqlite3.connect(DB_PATH)
test_r = test[["StockCode","WeekStart","weekly_qty","sku_cv_pct"]].copy()
test_r["xgb_pred"] = xgb_preds
test_r["pct_error"] = (
    np.abs(test_r["weekly_qty"] - test_r["xgb_pred"])
    / test_r["weekly_qty"].replace(0, np.nan) * 100
)
test_r.to_sql("test_predictions", conn, if_exists="replace", index=False)

seg_rows = (
    [{"StockCode": s, "segment": "stable",
      "cv_pct": float(sku_master[sku_master["StockCode"]==s]["cv_pct"].values[0])} for s in stable] +
    [{"StockCode": s, "segment": "volatile",
      "cv_pct": float(sku_master[sku_master["StockCode"]==s]["cv_pct"].values[0])} for s in volatile] +
    [{"StockCode": s, "segment": "intermittent",
      "cv_pct": float(sku_master[sku_master["StockCode"]==s]["cv_pct"].values[0])} for s in intermittent]
)
pd.DataFrame(seg_rows).to_sql("sku_segments", conn, if_exists="replace", index=False)
conn.commit()
conn.close()

print(f"     model.pkl and retail.db saved")

print("\n" + "=" * 65)
print("  STEP 4 COMPLETE")
print("=" * 65)
print(f"""
  SEGMENTATION:
    Stable       : {len(stable):,} SKUs -> XGBoost MAPE = {xgb_mape}%
    Volatile     : {len(volatile):,} SKUs -> Monte Carlo
    Intermittent : {len(intermittent):,} SKUs -> Monte Carlo
""")
