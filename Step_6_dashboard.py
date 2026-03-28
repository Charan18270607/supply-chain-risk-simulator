"""
SUPPLY CHAIN RISK SIMULATOR — Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import plotly.express as px
import plotly.graph_objects as go

# ── CONFIG ────────────────────────────────────────────────────────────────────
FOLDER  = r"C:/Users/srich/OneDrive/Desktop/Project for deposco"
DB_PATH = os.path.join(FOLDER, "retail.db")

st.set_page_config(
    page_title = "Supply Chain Risk Simulator",
    page_icon  = "📦",
    layout     = "wide",
)

RISK_COLOR = {
    "CRITICAL": "#E24B4A",
    "HIGH":     "#EF9F27",
    "MEDIUM":   "#378ADD",
    "LOW":      "#1D9E75",
}

# ── DATA LOADERS ──────────────────────────────────────────────────────────────
@st.cache_data
def load(query):
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql(query, conn)
    conn.close()
    return df

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📦 Supply Chain\nRisk Simulator")
    st.caption("Online Retail II · 3,701 SKUs · 2009–2011")
    st.divider()
    page = st.radio("", [
        "📊 Executive Summary",
        "🎲 Stockout Risk Analysis",
        "📈 Demand Forecasting",
        "⚙️  Inventory Optimization",
    ])
    st.divider()
    st.caption("Built by Sricharan N.C.")
    st.caption("MS Applied Statistics · UT Arlington")
    st.caption("Stack: Python · XGBoost · Monte Carlo · Streamlit")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Executive Summary":
    st.title("📊 Executive Summary")
    st.markdown("**UK wholesale gift retailer** · 776,871 cleaned transactions · £17M revenue · 3,701 SKUs")
    st.divider()

    mc  = load("SELECT * FROM monte_carlo_results")
    txn = load("SELECT YearMonth, SUM(Revenue) as rev, SUM(Quantity) as qty FROM transactions GROUP BY YearMonth ORDER BY YearMonth")

    # ── KPI row ──
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Revenue",          "£17.1M")
    c2.metric("Total Units Sold",       "10.5M")
    c3.metric("SKUs Analyzed",          f"{len(mc):,}")
    c4.metric("HIGH / CRITICAL Risk",   f"{(mc['risk_tier'].isin(['HIGH','CRITICAL'])).sum():,} SKUs",
              delta="need attention", delta_color="inverse")
    c5.metric("Annual Savings Potential", "£1.27M",
              delta="via EOQ optimization")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Portfolio Risk Distribution")
        rc = mc["risk_tier"].value_counts().reindex(["CRITICAL","HIGH","MEDIUM","LOW"]).reset_index()
        rc.columns = ["Risk Tier","Count"]
        fig = px.bar(rc, x="Risk Tier", y="Count",
                     color="Risk Tier",
                     color_discrete_map=RISK_COLOR,
                     text="Count")
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=350,
                          xaxis_title="", yaxis_title="Number of SKUs",
                          margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly Revenue Trend")
        txn["YearMonth"] = txn["YearMonth"].astype(str)
        fig2 = px.area(txn, x="YearMonth", y="rev",
                       color_discrete_sequence=["#378ADD"])
        fig2.update_layout(height=350, xaxis_title="",
                           yaxis_title="Monthly Revenue (£)",
                           margin=dict(t=20,b=20))
        fig2.update_xaxes(nticks=12, tickangle=45)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Risk vs Revenue scatter ──
    st.subheader("Stockout Risk vs Revenue — All SKUs")
    st.caption("Bubble size = mean weekly demand. Top-right = highest priority to fix.")
    fig3 = px.scatter(
        mc,
        x     = "stockout_prob_pct",
        y     = "total_revenue",
        color = "risk_tier",
        size  = "mean_weekly_qty",
        hover_name = "Description",
        hover_data = ["StockCode","stockout_prob_pct","reorder_point_optimal","eoq"],
        color_discrete_map = RISK_COLOR,
        labels = {"stockout_prob_pct": "Stockout Probability (%)",
                  "total_revenue": "Total Revenue (£)",
                  "risk_tier": "Risk Tier"},
        size_max = 30,
    )
    fig3.update_layout(height=480, margin=dict(t=20,b=20))
    st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: STOCKOUT RISK ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎲 Stockout Risk Analysis":
    st.title("🎲 Stockout Risk Analysis")
    st.markdown(f"Monte Carlo simulation — **1,000 scenarios per SKU** — 14-day lead time — 95% service level target")
    st.divider()

    mc = load("SELECT * FROM monte_carlo_results")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        risk_filter = st.multiselect(
            "Risk tier", ["CRITICAL","HIGH","MEDIUM","LOW"],
            default=["CRITICAL","HIGH"]
        )
    with col2:
        min_rev = st.slider("Min revenue (£)", 0, 50000, 1000, step=1000)
    with col3:
        sort_by = st.selectbox("Sort by", ["stockout_prob_pct","total_revenue","annual_cost_saving"])

    filtered = mc[
        mc["risk_tier"].isin(risk_filter) &
        (mc["total_revenue"] >= min_rev)
    ].sort_values(sort_by, ascending=False).head(30)

    # ── Stockout probability bar chart ──
    st.subheader(f"Stockout Probability — Top {len(filtered)} SKUs")
    fig = px.bar(
        filtered,
        x     = "Description",
        y     = "stockout_prob_pct",
        color = "risk_tier",
        color_discrete_map = RISK_COLOR,
        text  = "stockout_prob_pct",
        hover_data = ["StockCode","reorder_point_current","reorder_point_optimal","eoq"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(height=450, xaxis_tickangle=-45, showlegend=True,
                      xaxis_title="", yaxis_title="Stockout Probability (%)",
                      yaxis=dict(range=[0, 105]),
                      margin=dict(t=20,b=120))
    st.plotly_chart(fig, use_container_width=True)

    # ── Demand distribution drill-down ──
    st.subheader("Demand Distribution During Lead Time — Single SKU")
    st.caption("Select a SKU to see the full Monte Carlo distribution of simulated demand scenarios.")

    sku_options = filtered["Description"].tolist()
    if sku_options:
        selected_desc = st.selectbox("Select SKU", sku_options)
        row = filtered[filtered["Description"] == selected_desc].iloc[0]

        # Load simulation distribution
        sim_data = load(f"""
            SELECT sim_demand FROM sim_distributions
            WHERE StockCode = '{row['StockCode']}'
        """)

        col1, col2 = st.columns([2, 1])
        with col1:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=sim_data["sim_demand"], nbinsx=50,
                marker_color="#378ADD", opacity=0.75,
                name="Simulated demand"
            ))
            fig2.add_vline(
                x=row["current_stock_proxy"],
                line_color="#E24B4A", line_width=2.5,
                annotation_text=f"Current stock: {row['current_stock_proxy']:,.0f}",
                annotation_position="top right"
            )
            fig2.add_vline(
                x=row["p95_lt_demand"],
                line_color="#EF9F27", line_dash="dash", line_width=2,
                annotation_text=f"95th pct: {row['p95_lt_demand']:,.0f}",
                annotation_position="top left"
            )
            fig2.update_layout(
                title=f"{selected_desc} — 1,000 simulated demand scenarios over 14-day lead time",
                xaxis_title="Total demand during lead time (units)",
                yaxis_title="Frequency",
                height=380,
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            st.metric("Stockout Probability",  f"{row['stockout_prob_pct']:.1f}%")
            st.metric("Current Stock Proxy",   f"{row['current_stock_proxy']:,.0f} units")
            st.metric("Expected LT Demand",    f"{row['expected_lt_demand']:,.0f} units")
            st.metric("95th Pct LT Demand",    f"{row['p95_lt_demand']:,.0f} units")
            st.metric("Optimal Reorder Point", f"{row['reorder_point_optimal']:,.0f} units")
            st.metric("Recommended EOQ",       f"{row['eoq']:,.0f} units")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: DEMAND FORECASTING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Demand Forecasting":
    st.title("📈 Demand Forecasting")
    st.markdown("XGBoost model trained on **986 stable SKUs** (cv ≤ 100%, 20+ weeks history)")
    st.divider()

    # Model metrics banner
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model",          "XGBoost")
    col2.metric("Stable SKUs",    "986")
    col3.metric("Training period","Feb 2010 → Sep 2011")
    col4.metric("Test period",    "12 weeks hold-out")

    st.info("""
    **Methodology note:** This dataset contains B2B wholesale transactions.
    Customers place irregular bulk orders — not steady weekly purchases.
    XGBoost captures the directional trend and seasonality signals,
    and feeds into Monte Carlo simulation as a demand estimator.
    The Monte Carlo output (stockout probability) is the primary business deliverable.
    """)

    st.divider()

    # SKU weekly demand chart
    st.subheader("Weekly Demand — Any SKU")
    sku_list = load("""
        SELECT DISTINCT s.StockCode, s.Description
        FROM sku_master s
        JOIN sku_segments seg ON s.StockCode = seg.StockCode
        WHERE seg.segment = 'stable'
        ORDER BY s.total_revenue DESC
        LIMIT 100
    """)
    selected = st.selectbox(
        "Select SKU (top 100 by revenue, stable segment)",
        sku_list.apply(lambda r: f"{r['Description']} ({r['StockCode']})", axis=1).tolist()
    )
    sku_code = selected.split("(")[-1].rstrip(")")

    weekly = load(f"""
        SELECT WeekStart, weekly_qty
        FROM weekly_demand
        WHERE StockCode = '{sku_code}'
        ORDER BY WeekStart
    """)
    weekly["WeekStart"] = pd.to_datetime(weekly["WeekStart"])

    # Rolling average
    weekly["rolling_4w"] = weekly["weekly_qty"].rolling(4, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=weekly["WeekStart"], y=weekly["weekly_qty"],
        name="Actual demand", line=dict(color="#378ADD", width=1),
        opacity=0.6
    ))
    fig.add_trace(go.Scatter(
        x=weekly["WeekStart"], y=weekly["rolling_4w"],
        name="4-week rolling avg", line=dict(color="#EF9F27", width=2.5)
    ))
    fig.update_layout(
        title=f"{selected} — Weekly demand history",
        xaxis_title="Week", yaxis_title="Units",
        height=400, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean weekly demand", f"{weekly['weekly_qty'].mean():.0f} units")
    col2.metric("Std deviation",      f"{weekly['weekly_qty'].std():.0f} units")
    col3.metric("Peak week",          f"{weekly['weekly_qty'].max():,} units")
    col4.metric("Weeks of data",      f"{len(weekly)}")

    # Seasonality
    st.subheader("Monthly Seasonality Pattern")
    monthly = load(f"""
        SELECT SUBSTR(WeekStart, 1, 7) AS month, SUM(weekly_qty) AS qty
        FROM weekly_demand WHERE StockCode = '{sku_code}'
        GROUP BY month ORDER BY month
    """)
    fig2 = px.bar(monthly, x="month", y="qty",
                  color_discrete_sequence=["#1D9E75"],
                  labels={"month":"Month","qty":"Total Units"})
    fig2.update_layout(height=300, xaxis_tickangle=45, margin=dict(t=20,b=20))
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: INVENTORY OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "⚙️  Inventory Optimization":
    st.title("⚙️ Inventory Optimization")
    st.markdown("EOQ + Safety Stock optimization across all 3,701 SKUs · 95% service level target")
    st.divider()

    mc = load("SELECT * FROM monte_carlo_results")

    # Summary KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Annual Saving",    f"£{mc['annual_cost_saving'].sum():,.0f}")
    c2.metric("SKUs needing ROP update",
              str(int((mc["reorder_point_optimal"] > mc["reorder_point_current"]).sum())))
    c3.metric("Avg safety stock needed",
              f"{mc['safety_stock'].mean():.0f} units")

    st.divider()

    # Current vs optimal reorder point — top SKUs by saving
    st.subheader("Current vs Optimal Reorder Point — Top 20 SKUs by Revenue at Risk")
    top20 = (
        mc[mc["risk_tier"].isin(["CRITICAL","HIGH"])]
        .sort_values("total_revenue", ascending=False)
        .head(20)
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Current ROP", x=top20["Description"],
        y=top20["reorder_point_current"],
        marker_color="#B5D4F4", opacity=0.9,
    ))
    fig.add_trace(go.Bar(
        name="Optimal ROP", x=top20["Description"],
        y=top20["reorder_point_optimal"],
        marker_color="#185FA5",
    ))
    fig.update_layout(
        barmode="group", height=440,
        xaxis_tickangle=-45, xaxis_title="",
        yaxis_title="Reorder Point (units)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=20, b=140),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Full recommendation table
    st.subheader("Full Optimization Recommendations")
    risk_filter = st.multiselect(
        "Filter by risk tier",
        ["CRITICAL","HIGH","MEDIUM","LOW"],
        default=["CRITICAL","HIGH"]
    )
    show = mc[mc["risk_tier"].isin(risk_filter)]\
             .sort_values("annual_cost_saving", ascending=False)\
             [["StockCode","Description","risk_tier","mean_weekly_qty",
               "stockout_prob_pct","reorder_point_current","reorder_point_optimal",
               "safety_stock","eoq","annual_cost_saving"]]\
             .rename(columns={
                 "mean_weekly_qty"       : "Avg Wkly Demand",
                 "stockout_prob_pct"     : "Stockout %",
                 "reorder_point_current" : "Current ROP",
                 "reorder_point_optimal" : "Optimal ROP",
                 "safety_stock"          : "Safety Stock",
                 "eoq"                   : "EOQ",
                 "annual_cost_saving"    : "Annual Saving £",
             })

    def color_risk(val):
        c = RISK_COLOR.get(val, "")
        return f"background-color:{c}22; color:{c}; font-weight:bold"

    st.dataframe(
        show.style.map(color_risk, subset=["risk_tier"]),
        use_container_width=True,
        height=500,
    )

    # EOQ explanation
    with st.expander("How is the optimal reorder point calculated?"):
        st.markdown("""
        **Safety Stock** = z × σ × √(lead_time_weeks)
        - z = 1.645 (for 95% service level)
        - σ = standard deviation of weekly demand (from 2 years of history)
        - lead_time = 2 weeks (14 days)

        **EOQ (Economic Order Quantity)** = √(2DS / H)
        - D = annual demand (mean weekly × 52)
        - S = £50 fixed ordering cost per purchase order
        - H = unit price × 25% annual holding rate

        **Optimal Reorder Point** = Expected lead-time demand + Safety Stock

        The EOQ minimizes the total annual cost of holding inventory
        plus placing orders. Ordering too often = high order costs.
        Ordering too much = high holding costs. EOQ finds the sweet spot.
        """)
