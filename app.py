"""Afficionado Coffee Roasters - Demand Forecasting Dashboard (Streamlit)."""
import io, os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import forecasting as fc

st.set_page_config(page_title="Afficionado Forecasting", page_icon="☕", layout="wide")


@st.cache_data(show_spinner="Loading data...")
def load(file_bytes, name, path, start_date):
    if file_bytes is None:
        df = pd.read_csv(path)
    elif name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(io.BytesIO(file_bytes))
    out = fc.prepare(df, start_date)
    return out, out.attrs.get("reconstructed_days")


@st.cache_data(show_spinner="Running rolling validation...")
def run_backtest(df, store, target, category, model):
    return fc.backtest(model, fc.daily_series(df, store, target, category))


@st.cache_data(show_spinner="Training hourly model...")
def run_hourly(df, store, days):
    h = fc.hourly_series(df, store)
    return fc.hourly_forecast(h, days), fc.hourly_backtest(h)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("☕ Controls")
up = st.sidebar.file_uploader("Upload transactions file (.xlsx / .csv)", type=["xlsx", "xls", "csv"])
start = st.sidebar.date_input("First day of data", pd.Timestamp("2025-01-01"),
                              help="Official file has no date column; days are rebuilt from the time-of-day resets.")
path = "sample_transactions.csv"
if up is None and not os.path.exists(path):
    st.error("Upload the Afficionado CSV, or run `python generate_sample_data.py` for demo data.")
    st.stop()
if up is None:
    st.sidebar.info("Using bundled sample data.")
df, ndays = load(up.getvalue() if up else None, up.name if up else "", path, str(start))
if ndays:
    st.sidebar.caption(f"Date column missing: rebuilt {ndays} days from row order ({df.ts.min():%d %b} to {df.ts.max():%d %b}).")

store = st.sidebar.selectbox("Store", sorted(df.store.unique()))
horizon = st.sidebar.slider("Forecast horizon (days)", 1, 30, 7)
target_label = st.sidebar.radio("Metric", ["Revenue", "Quantity"], horizontal=True)
target = target_label.lower()
category = st.sidebar.selectbox("Product category", ["All"] + sorted(df.product_category.unique()))
model = st.sidebar.selectbox("Model", fc.DAILY_MODELS, index=fc.DAILY_MODELS.index("SARIMA"))
unit = "$" if target == "revenue" else "units"

st.title("Afficionado Coffee Roasters - Demand Forecasting")
st.caption(f"Data: {df.ts.min():%d %b %Y} to {df.ts.max():%d %b %Y} · {len(df):,} transactions · {df.store.nunique()} stores")

s = fc.daily_series(df, store, target, category)
m, act, prd, sigma = run_backtest(df, store, target, category, model)
fdf = fc.forecast_with_interval(model, s, horizon, sigma)

# ------------------------------------------------------------------ KPIs
total = fdf.forecast.sum()
c = st.columns(5)
c[0].metric("Forecast Accuracy", f"{m['Forecast Accuracy %']:.1f}%")
c[1].metric("Peak Demand Capture", f"{m['Peak Capture Rate %']:.0f}%")
c[2].metric(f"Next {horizon}d {target_label}", f"{total:,.0f} {unit}")
c[3].metric("MAE", f"{m['MAE']:,.1f}")
c[4].metric("MAPE", f"{m['MAPE %']:.1f}%")

c2 = st.columns(4)
c2[0].metric("Revenue Forecast Error", f"{m['Revenue Forecast Error %']:.1f}%", help="Error on the period total, avg over validation folds")
c2[1].metric("Lead Time Accuracy 1-7d", f"{m['Lead 1-7d Accuracy %']:.1f}%")
c2[2].metric("Lead Time Accuracy 8-14d", f"{m['Lead 8-14d Accuracy %']:.1f}%")
c2[3].metric("Store Forecast Stability", f"{max(0, 100 - m['Stability (MAPE std)']):.1f}", help="100 minus std-dev of MAPE across folds; higher = steadier")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast", "🔥 Hourly heatmap", "⚖️ Model comparison", "🏬 Store & category view"])

# ------------------------------------------------------------------ tab 1
with tab1:
    hist = s.iloc[-60:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="Actual", line=dict(color="#4a3728"))
    fig.add_scatter(x=fdf.index, y=fdf.upper, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fdf.index, y=fdf.lower, fill="tonexty", fillcolor="rgba(201,123,58,.25)",
                    line=dict(width=0), name="95% interval")
    fig.add_scatter(x=fdf.index, y=fdf.forecast, name="Forecast", line=dict(color="#c97b3a", width=3))
    fig.add_scatter(x=fdf.index, y=fdf.best_case, name="Best case (+15%)", line=dict(dash="dot", color="green"))
    fig.add_scatter(x=fdf.index, y=fdf.worst_case, name="Worst case (-15%)", line=dict(dash="dot", color="crimson"))
    fig.update_layout(title=f"{store}: daily {target_label.lower()} forecast ({model})", yaxis_title=unit,
                      hovermode="x unified", height=450)
    st.plotly_chart(fig, use_container_width=True)
    peak_day = fdf.forecast.idxmax()
    st.success(f"Expected peak day: **{peak_day:%A, %d %b}** (~{fdf.forecast.max():,.0f} {unit}). "
               f"Planning range for the period: {fdf.lower.sum():,.0f} - {fdf.upper.sum():,.0f} {unit}.")
    st.subheader("Demand-spike sensitivity")
    sc1, sc2 = st.columns(2)
    sp = sc1.slider("Spike above forecast (%)", 5, 50, 20)
    sd = sc2.slider("Spike lasts (days)", 1, max(1, horizon), min(3, horizon))
    stbl = fc.spike_table(fdf, sp, sd)
    extra = stbl.spiked.sum() - stbl.forecast.sum()
    exceeds = int((stbl.spiked > stbl.upper_95).sum())
    sf = go.Figure()
    sf.add_scatter(x=stbl.index, y=stbl.forecast, name="Forecast")
    sf.add_scatter(x=stbl.index, y=stbl.spiked, name=f"Spiked (+{sp}%)", line=dict(color="crimson"))
    sf.add_scatter(x=stbl.index, y=stbl.upper_95, name="95% upper bound", line=dict(dash="dot"))
    sf.update_layout(height=300, yaxis_title=unit); st.plotly_chart(sf, use_container_width=True)
    st.info(f"A {sp}% spike for {sd} day(s) adds ~{extra:,.0f} {unit}. "
            + (f"It exceeds the 95% upper bound on {exceeds} day(s): plan buffer stock/extra staff."
               if exceeds else "It stays within the 95% upper bound: normal buffer should cover it."))
    out = fdf.round(1).rename_axis("date").reset_index()
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button("Download forecast CSV", out.to_csv(index=False), f"forecast_{store}.csv")

# ------------------------------------------------------------------ tab 2
with tab2:
    hd = min(horizon, 7)
    st.caption("Hourly transaction volume, Gradient Boosting with lag 1/24/168, rolling averages, hour and day-of-week features. Capped at 7 days.")
    hf, (hm, hbase) = run_hourly(df, store, hd)
    grid = hf.to_frame("v")
    grid["date"] = grid.index.strftime("%a %d %b"); grid["hour"] = grid.index.hour
    pv = grid.pivot(index="date", columns="hour", values="v").reindex(grid.date.unique())
    pv = pv.loc[:, (pv.columns >= 6) & (pv.columns <= 20)]
    hm_fig = go.Figure(go.Heatmap(z=pv.values, x=[f"{h}:00" for h in pv.columns], y=pv.index,
                                  colorscale="YlOrBr", colorbar=dict(title="txns")))
    hm_fig.update_layout(height=120 + 55 * len(pv), yaxis_autorange="reversed", title=f"{store}: predicted transactions per hour")
    st.plotly_chart(hm_fig, use_container_width=True)
    top = hf.nlargest(3)
    st.info("Top predicted rush hours: " + " · ".join(f"**{t:%a %H:00}** ({v:.0f} txns)" for t, v in top.items()))
    cmp = pd.DataFrame({"Gradient Boosting": hm, "Naive (same hour last week)": hbase}).T[["MAE", "RMSE", "MAPE %"]]
    cmp["Peak Error Rate %"] = [hm["Peak Error Rate %"], float("nan")]
    st.write("Hold-out test (last 7 days):"); st.dataframe(cmp.round(2))

# ------------------------------------------------------------------ tab 3
with tab3:
    if st.button("Compare all models (rolling validation, 3 folds x 14 days)"):
        rows, curves = {}, {}
        prog = st.progress(0.0)
        for i, mod in enumerate(fc.DAILY_MODELS):
            r = run_backtest(df, store, target, category, mod)
            rows[mod] = r[0]; curves[mod] = r[2]; prog.progress((i + 1) / len(fc.DAILY_MODELS))
        tbl = pd.DataFrame(rows).T[["MAE", "RMSE", "MAPE %", "Peak Error Rate %", "Forecast Accuracy %", "Revenue Forecast Error %"]].round(2)
        st.dataframe(tbl.style.highlight_min(subset=["MAE", "RMSE", "MAPE %", "Peak Error Rate %"], color="#cfe8cf"),
                     use_container_width=True)
        st.success(f"Best by MAE: **{tbl.MAE.idxmin()}**")
        f2 = go.Figure(); f2.add_scatter(x=act.index, y=act, name="Actual", line=dict(color="black", width=3))
        for mod, p in curves.items():
            f2.add_scatter(x=p.index, y=p, name=mod)
        f2.update_layout(title="Last validation fold: actual vs models", height=420)
        st.plotly_chart(f2, use_container_width=True)
    else:
        st.write("Click the button to evaluate Naive, Moving Average, Exponential Smoothing, SARIMA, Gradient Boosting"
                 + (", Prophet." if fc.HAS_PROPHET else ". (Install `prophet` to add Prophet.)"))

# ------------------------------------------------------------------ tab 4
with tab4:
    stores = sorted(df.store.unique()); rows = []
    for st_ in stores:
        ss = fc.daily_series(df, st_, target, category)
        f = fc.fit_predict("Exponential Smoothing", ss, horizon)
        w = ss.iloc[-14:]
        rows.append({"Store": st_, f"Forecast {horizon}d": f.sum(), "Last 14d daily avg": w.mean(),
                     "Volatility (CV %)": w.std() / w.mean() * 100 if w.mean() else 0})
    t = pd.DataFrame(rows).round(1)
    st.dataframe(t, hide_index=True, use_container_width=True)
    st.plotly_chart(go.Figure(go.Bar(x=t.Store, y=t[f"Forecast {horizon}d"], marker_color="#c97b3a"))
                    .update_layout(title=f"Forecast {target_label.lower()} by store ({horizon} days)", height=350),
                    use_container_width=True)
    st.subheader(f"Category-level forecast: {store}")
    st.dataframe(fc.category_forecast(df, store, horizon, target).round(1), hide_index=True, use_container_width=True)
    st.caption("Higher forecast + higher volatility = prioritise inventory buffer and extra staffing.")
    cats = df[df.store == store].groupby("product_category")["transaction_qty" if target == "quantity" else "revenue"].sum().sort_values()
    st.plotly_chart(go.Figure(go.Bar(x=cats.values, y=cats.index, orientation="h", marker_color="#4a3728"))
                    .update_layout(title=f"{store}: total {target_label.lower()} by category", height=350),
                    use_container_width=True)
