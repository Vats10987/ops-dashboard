"""
Operations KPI Dashboard: validation, anomaly detection and demand forecasting
=============================================================================
Streamlit + Plotly app on real order data (UCI Online Retail, 541,909 rows).

Sections
  1. Data validation   - row counts at each cleaning step + a reconciliation check
  2. KPIs              - revenue, orders, customers, average order value
  3. Anomaly detection - daily order volume vs. a rolling median (robust z-score)
  4. Weekly pattern    - average orders by weekday (planning / staffing)
  5. Forecast          - 8-week daily forecast: seasonal-naive vs. Holt-Winters (WAPE)
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing

UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "00352/Online%20Retail.xlsx")
st.set_page_config(page_title="Operations KPI Dashboard", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading 541,909 order lines (first load ~1 min)...")
def load_raw():
    if os.environ.get("SYNTHETIC_TEST") == "1":
        rng = np.random.default_rng(0)
        n = 30000
        days = pd.date_range("2010-12-01", "2011-12-09", freq="D")
        df = pd.DataFrame({
            "InvoiceNo": [("C" if rng.random() < .02 else "") + str(536000 + i // 4) for i in range(n)],
            "StockCode": rng.integers(1, 300, n).astype(str),
            "Quantity": rng.integers(-2, 20, n),
            "InvoiceDate": rng.choice(days, n) + pd.to_timedelta(rng.integers(8, 18, n), unit="h"),
            "UnitPrice": rng.uniform(0, 10, n).round(2),
            "CustomerID": np.where(rng.random(n) < .2, np.nan, rng.integers(12000, 16000, n)),
            "Country": rng.choice(["United Kingdom", "Germany", "France"], n, p=[.9, .05, .05]),
        })
        return df
    return pd.read_excel(UCI_URL)


@st.cache_data
def clean(raw: pd.DataFrame):
    steps = [("Raw order lines", len(raw))]
    df = raw.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df[~df["InvoiceNo"].str.startswith("C")]
    steps.append(("After removing cancellations", len(df)))
    df = df[df["CustomerID"].notna()]
    steps.append(("After removing missing customer IDs", len(df)))
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    steps.append(("After removing non-positive quantity/price", len(df)))
    df = df.drop_duplicates()
    steps.append(("After removing exact duplicates", len(df)))
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df["Date"] = df["InvoiceDate"].dt.normalize()
    return df, pd.DataFrame(steps, columns=["Step", "Rows"])


def daily_orders(df):
    s = df.groupby("Date")["InvoiceNo"].nunique().asfreq("D", fill_value=0)
    return s.iloc[:-1]                       # last day may be partial


def flag_anomalies(s, window=28, threshold=3.5):
    """Robust z-score vs. rolling median/MAD; trading days only (closed days are 0)."""
    open_days = s[s > 0]
    med = open_days.rolling(window, min_periods=10, center=True).median()
    mad = (open_days - med).abs().rolling(window, min_periods=10, center=True).median()
    z = 0.6745 * (open_days - med) / mad.replace(0, np.nan)
    return pd.DataFrame({"orders": open_days, "median": med, "z": z,
                         "anomaly": z.abs() > threshold})


def forecast(s, horizon=56):
    train, test = s.iloc[:-horizon], s.iloc[-horizon:]
    naive = np.tile(train.iloc[-7:].values, int(np.ceil(horizon / 7)))[:horizon]
    hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7).fit()
    hw_fc = np.clip(hw.forecast(horizon).values, 0, None)
    wape = lambda y, f: np.abs(y - f).sum() / y.sum()
    return train, test, naive, hw_fc, wape(test.values, naive), wape(test.values, hw_fc)


# ---------------------------------------------------------------- UI
st.title("Operations KPI Dashboard")
st.caption("Real order data (UCI Online Retail, Dec 2010 to Dec 2011): validation, "
           "anomaly detection and demand forecasting.")

raw = load_raw()
df_all, steps = clean(raw)

countries = ["All"] + sorted(df_all["Country"].unique().tolist())
country = st.sidebar.selectbox("Country", countries)
threshold = st.sidebar.slider("Anomaly threshold (robust z-score)", 2.5, 5.0, 3.5, 0.5)
df = df_all if country == "All" else df_all[df_all["Country"] == country]

# 1. Validation
with st.expander("1. Data validation", expanded=True):
    c1, c2 = st.columns([2, 1])
    c1.dataframe(steps.assign(Kept=lambda d: (d["Rows"] / d["Rows"].iloc[0]).map("{:.1%}".format)),
                 hide_index=True, width="stretch")
    monthly_total = df_all.groupby(df_all["Date"].dt.to_period("M"))["Revenue"].sum().sum()
    line_total = df_all["Revenue"].sum()
    ok = abs(monthly_total - line_total) < 0.01
    c2.metric("Reconciliation: monthly vs. line-level revenue",
              "PASS" if ok else "FAIL", f"diff {monthly_total - line_total:.2f}")

# 2. KPIs
st.subheader("2. KPIs" + ("" if country == "All" else f" ({country})"))
k1, k2, k3, k4 = st.columns(4)
k1.metric("Revenue", f"{df['Revenue'].sum():,.0f}")
k2.metric("Orders", f"{df['InvoiceNo'].nunique():,}")
k3.metric("Customers", f"{df['CustomerID'].nunique():,}")
k4.metric("Avg order value", f"{df['Revenue'].sum() / max(df['InvoiceNo'].nunique(), 1):,.2f}")

monthly = (df.groupby(df["Date"].dt.to_period("M").dt.to_timestamp())
             .agg(revenue=("Revenue", "sum"), orders=("InvoiceNo", "nunique")).iloc[:-1])
st.plotly_chart(px.bar(monthly, y="revenue", title="Monthly revenue (full months)"),
                width="stretch")

# 3. Anomalies
st.subheader("3. Anomaly detection: daily order volume")
s = daily_orders(df)
an = flag_anomalies(s, threshold=threshold)
fig = go.Figure()
fig.add_trace(go.Scatter(x=an.index, y=an["orders"], name="Orders", mode="lines"))
fig.add_trace(go.Scatter(x=an.index, y=an["median"], name="Rolling median", line=dict(dash="dash")))
hits = an[an["anomaly"]]
fig.add_trace(go.Scatter(x=hits.index, y=hits["orders"], name="Anomaly", mode="markers",
                         marker=dict(size=10, color="red")))
fig.update_layout(title=f"{len(hits)} anomalous trading days (|robust z| > {threshold})")
st.plotly_chart(fig, width="stretch")
if len(hits):
    st.dataframe(hits[["orders", "median", "z"]].round(2), width="stretch")

# 4. Weekly pattern
st.subheader("4. Weekly demand pattern")
wk = s.groupby(s.index.dayofweek).mean().rename(index=dict(enumerate(
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
st.plotly_chart(px.bar(wk, title="Average orders by weekday", labels={"value": "orders", "index": ""}),
                width="stretch")

# 5. Forecast
st.subheader("5. Eight-week demand forecast")
train, test, naive, hw_fc, w_naive, w_hw = forecast(s)
c1, c2 = st.columns(2)
c1.metric("Seasonal-naive WAPE", f"{w_naive:.1%}")
c2.metric("Holt-Winters WAPE", f"{w_hw:.1%}", f"{(w_hw - w_naive) * 100:+.1f} pts vs. baseline",
          delta_color="inverse")
ff = go.Figure()
ff.add_trace(go.Scatter(x=train.index[-120:], y=train.iloc[-120:], name="History"))
ff.add_trace(go.Scatter(x=test.index, y=test, name="Actual"))
ff.add_trace(go.Scatter(x=test.index, y=naive, name="Seasonal-naive", line=dict(dash="dot")))
ff.add_trace(go.Scatter(x=test.index, y=hw_fc, name="Holt-Winters", line=dict(dash="dash")))
st.plotly_chart(ff, width="stretch")
st.caption("The simpler model is kept when it wins: every forecast is judged against a baseline.")
