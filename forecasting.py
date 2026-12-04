"""Forecasting engine: time-series construction, features, models, metrics, intervals."""
import warnings
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
try:
    from prophet import Prophet
    HAS_PROPHET = True
except Exception:
    HAS_PROPHET = False

DAILY_MODELS = ["Naive (seasonal, 7d)", "Moving Average (7d)", "Exponential Smoothing",
                "SARIMA", "Gradient Boosting"] + (["Prophet"] if HAS_PROPHET else [])


# ---------------------------------------------------------------- data prep
def prepare(df: pd.DataFrame, start_date="2025-01-01") -> pd.DataFrame:
    """Standardise columns and build a timestamp.
    The official dataset has NO date column (only `year` + `transaction_time`). Rows are in chronological
    order, so a new day is detected whenever the clock time goes backwards. Day 0 = start_date."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    t = pd.to_timedelta(df["transaction_time"].astype(str))
    if "transaction_date" in df.columns:
        date = pd.to_datetime(df["transaction_date"])
    elif {"year", "month", "day"} <= set(df.columns):
        date = pd.to_datetime(df[["year", "month", "day"]])
    else:
        df = df.sort_values("transaction_id", kind="stable").reset_index(drop=True)
        t = pd.to_timedelta(df["transaction_time"].astype(str))
        day = (t.diff() < pd.Timedelta(0)).cumsum()
        date = pd.Timestamp(start_date) + pd.to_timedelta(day, unit="D")
        df.attrs["reconstructed_days"] = int(day.max()) + 1
    df["ts"] = date.dt.normalize() + t
    df["revenue"] = df["transaction_qty"] * df["unit_price"]
    df["store"] = df["store_location"].astype(str)
    return df


def daily_series(df, store, target="revenue", category=None) -> pd.Series:
    d = df[df.store == store]
    if category and category != "All":
        d = d[d.product_category == category]
    col = "revenue" if target == "revenue" else "transaction_qty"
    s = d.groupby(d.ts.dt.normalize())[col].sum()
    idx = pd.date_range(df.ts.min().normalize(), df.ts.max().normalize(), freq="D")
    return s.reindex(idx, fill_value=0.0).astype(float)          # missing days -> zero sales


def hourly_series(df, store) -> pd.Series:
    d = df[df.store == store]
    s = d.groupby(d.ts.dt.floor("h")).size()
    idx = pd.date_range(df.ts.min().normalize(), df.ts.max().normalize() + pd.Timedelta(hours=23), freq="h")
    return s.reindex(idx, fill_value=0).astype(float)


# ---------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    mask = y != 0
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE %": np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100 if mask.any() else np.nan}


def peak_stats(actual: pd.Series, pred: pd.Series, q=0.9) -> dict:
    thr = actual.quantile(q)
    peaks = actual >= thr
    pthr = pred.quantile(q)
    caught = (pred[peaks] >= pthr).mean() if peaks.any() else np.nan
    return {"Peak Capture Rate %": caught * 100, "Peak Error Rate %": (1 - caught) * 100}


# ---------------------------------------------------------------- features (GBR)
def _feat_row(hist: list, ts, kind):
    """Features for one step from history list (values up to t-1)."""
    if kind == "hourly":
        lags = [1, 24, 168]; roll = (24, 72)         # rolling = 1-day / 3-day
        f = {"hour": ts.hour, "dow": ts.dayofweek}
    else:
        lags = [1, 7, 14]; roll = (3, 7)             # rolling = 3-day / 7-day
        f = {"dow": ts.dayofweek}
    for l in lags:
        f[f"lag{l}"] = hist[-l] if len(hist) >= l else hist[0]
    for w in roll:
        f[f"roll{w}"] = float(np.mean(hist[-w:]))
    return f


def _gbr_fit(s: pd.Series, kind):
    X, y, hist = [], [], list(s.values[:1])
    start = 168 if kind == "hourly" else 14
    for i in range(1, len(s)):
        if i >= start:
            X.append(_feat_row(hist, s.index[i], kind)); y.append(s.values[i])
        hist.append(s.values[i])
    X = pd.DataFrame(X)
    m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, subsample=0.8, random_state=0)
    return m.fit(X, y), list(X.columns)


def _gbr_predict(m, cols, s, horizon, kind):
    hist, out = list(s.values), []
    freq = "h" if kind == "hourly" else "D"
    idx = pd.date_range(s.index[-1] + pd.Timedelta(1, freq), periods=horizon, freq=freq)
    for ts in idx:
        v = max(0.0, float(m.predict(pd.DataFrame([_feat_row(hist, ts, kind)])[cols])[0]))
        out.append(v); hist.append(v)
    return pd.Series(out, index=idx)


# ---------------------------------------------------------------- model dispatcher (daily)
def fit_predict(name, train: pd.Series, horizon: int) -> pd.Series:
    idx = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    v = train.values
    if name.startswith("Naive"):
        pred = np.array([v[-7 + (i % 7)] for i in range(horizon)])
    elif name.startswith("Moving"):
        h, pred = list(v), []
        for _ in range(horizon):
            pred.append(np.mean(h[-7:])); h.append(pred[-1])
    elif name == "Exponential Smoothing":
        pred = ExponentialSmoothing(train.clip(lower=0.1), trend="add", damped_trend=True,
                                    seasonal="add", seasonal_periods=7).fit().forecast(horizon).values
    elif name == "SARIMA":
        pred = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)).fit(disp=False).forecast(horizon).values
    elif name == "Gradient Boosting":
        m, cols = _gbr_fit(train, "daily")
        return _gbr_predict(m, cols, train, horizon, "daily")
    elif name == "Prophet":
        p = Prophet(weekly_seasonality=True, daily_seasonality=False).fit(
            pd.DataFrame({"ds": train.index, "y": v}))
        pred = p.predict(pd.DataFrame({"ds": idx}))["yhat"].values
    else:
        raise ValueError(name)
    return pd.Series(np.clip(pred, 0, None), index=idx)


def backtest(name, s: pd.Series, test_days=14, folds=3):
    """Rolling-origin validation. Returns (metrics dict, last-fold actual, last-fold pred, residual std)."""
    errs, last, fold_mape, rev_err, ape_by_day = [], None, [], [], []
    acts = []
    for k in range(folds, 0, -1):
        cut = len(s) - k * test_days
        if cut < 30:
            continue
        tr, te = s.iloc[:cut], s.iloc[cut:cut + test_days]
        pr = fit_predict(name, tr, len(te))
        errs.append(te.values - pr.values); acts.append(te.values); last = (te, pr)
        fold_mape.append(metrics(te.values, pr.values)["MAPE %"])
        rev_err.append(abs(te.sum() - pr.sum()) / te.sum() * 100)
        ape_by_day.append(np.abs(te.values - pr.values) / np.where(te.values == 0, np.nan, te.values) * 100)
    e, actual_all = np.concatenate(errs), np.concatenate(acts)
    m = metrics(actual_all, actual_all - e)
    m.update(peak_stats(last[0], last[1], 0.75))
    m["Forecast Accuracy %"] = max(0.0, 100 - m["MAPE %"])
    ape = np.nanmean(np.vstack(ape_by_day), axis=0)
    m["Revenue Forecast Error %"] = float(np.mean(rev_err))          # error on period total
    m["Lead 1-7d Accuracy %"] = float(100 - np.nanmean(ape[:7]))
    m["Lead 8-14d Accuracy %"] = float(100 - np.nanmean(ape[7:]))
    m["Stability (MAPE std)"] = float(np.std(fold_mape))               # lower = more stable
    return m, last[0], last[1], float(np.std(e))


def forecast_with_interval(name, s, horizon, sigma, z=1.96):
    f = fit_predict(name, s, horizon)
    width = z * sigma * np.sqrt(np.arange(1, horizon + 1) ** 0.5)     # widens gently with lead time
    return pd.DataFrame({"forecast": f, "lower": (f - width).clip(lower=0), "upper": f + width,
                         "best_case": f * 1.15, "worst_case": f * 0.85})


# ---------------------------------------------------------------- hourly
def hourly_backtest(h: pd.Series, test_days=7):
    cut = len(h) - test_days * 24
    tr, te = h.iloc[:cut], h.iloc[cut:]
    m, cols = _gbr_fit(tr, "hourly")
    pr = _gbr_predict(m, cols, tr, len(te), "hourly")
    out = metrics(te.values, pr.values); out.update(peak_stats(te, pr, 0.9))
    # naive baseline: same hour last week
    nv = pd.Series(tr.values[-168:][:len(te)], index=te.index)
    base = metrics(te.values, nv.values)
    return out, base


def hourly_forecast(h: pd.Series, days: int):
    m, cols = _gbr_fit(h, "hourly")
    return _gbr_predict(m, cols, h, days * 24, "hourly")


# ---------------------------------------------------------------- category forecast & spike sensitivity
def category_forecast(df, store, horizon, target="revenue"):
    rows = []
    for cat in sorted(df.product_category.unique()):
        s = daily_series(df, store, target, cat)
        try:
            fcst = fit_predict("Exponential Smoothing", s, horizon)
        except Exception:
            fcst = fit_predict("Moving Average (7d)", s, horizon)
        rows.append({"Category": cat, f"Forecast {horizon}d": fcst.sum(),
                     "Last 14d daily avg": s.iloc[-14:].mean(), "Forecast daily avg": fcst.mean()})
    return pd.DataFrame(rows).sort_values(f"Forecast {horizon}d", ascending=False)


def spike_table(fdf, spike_pct, spike_days):
    """What if demand runs spike_pct above forecast for the first spike_days? Compare with the 95% upper bound."""
    base = fdf.forecast.copy(); spiked = base.copy()
    spiked.iloc[:spike_days] *= 1 + spike_pct / 100
    return pd.DataFrame({"forecast": base, "spiked": spiked, "upper_95": fdf.upper})
