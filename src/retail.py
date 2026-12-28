"""Online Retail II data preparation for external validation of the demand model (step R.2).

Demand = net quantity per product and period: sales minus cancellations, floored at zero.
Excluded: exact duplicate rows, non-product codes, lines with price <= 0 and negative lines that are not
cancellations (manual stock adjustments). See step R.1 for the reasons.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RETAIL_DIR = PROJECT_ROOT / "data" / "online_retail"

FIRST_MONTH, LAST_MONTH = "2009-12", "2011-11"      # 24 full months (2011-12 has only 9 days)
PRODUCT_CODE = r"^\d{5}[A-Za-z]{0,2}$"              # 5 digits + optional letters, e.g. 22423, 85123A


def load_raw(folder=RETAIL_DIR):
    """Both yearly sheets of online_retail_II.xlsx as one table (cached as .pkl after the first read)."""
    folder = Path(folder)
    cache = folder / "online_retail_II.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    sheets = pd.read_excel(folder / "online_retail_II.xlsx", sheet_name=None)
    raw = pd.concat(sheets.values(), ignore_index=True)
    raw["Invoice"] = raw["Invoice"].astype(str)
    raw["StockCode"] = raw["StockCode"].astype(str)
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    raw.to_pickle(cache)
    return raw


def clean_lines(raw):
    """Invoice lines that count as demand (signed quantity) and the number of rows removed by each rule."""
    steps = {"raw lines": len(raw)}
    df = raw.drop_duplicates()
    steps["after removing duplicates"] = len(df)
    df = df[df["StockCode"].str.match(PRODUCT_CODE)]
    steps["after removing non-product codes"] = len(df)
    df = df[df["Price"] > 0]
    steps["after removing price <= 0"] = len(df)
    cancel = df["Invoice"].str.startswith("C")
    df = df[(~cancel & (df["Quantity"] > 0)) | (cancel & (df["Quantity"] < 0))]
    steps["after removing stock adjustments"] = len(df)
    df = df.assign(is_cancel=df["Invoice"].str.startswith("C"))
    return df[["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "is_cancel"]], steps



def periods(freq, first=FIRST_MONTH, last=LAST_MONTH):
    """Full periods between the start of `first` and the end of `last` ('M' = months, 'W' = weeks Mon–Sun)."""
    start, end = pd.Period(first, "M").start_time, pd.Period(last, "M").end_time
    rng = pd.period_range(start, end, freq=freq)
    return rng[(rng.start_time >= start) & (rng.end_time <= end)]


def net_demand(lines, freq):
    """Wide table: net quantity per product (rows) and full period (columns), floored at zero."""
    rng = periods(freq)
    period = lines["InvoiceDate"].dt.to_period(freq)
    wide = (lines.assign(period=period).groupby(["StockCode", "period"])["Quantity"].sum()
            .unstack(fill_value=0).reindex(columns=rng, fill_value=0))
    return wide.clip(lower=0)


def select_products(lines, min_units=100):
    """Products with at least min_units net units in EVERY full month (the DataCo complete_only idea)."""
    monthly = net_demand(lines, "M")
    return monthly.index[(monthly >= min_units).all(axis=1)]



def demand_panel(lines, products, freq):
    """Long panel (StockCode, period, demand) for the selected products."""
    wide = net_demand(lines, freq).reindex(products, fill_value=0)
    panel = wide.stack().rename("demand").reset_index()
    panel.columns = ["StockCode", "period", "demand"]
    return panel.sort_values(["StockCode", "period"]).reset_index(drop=True)


def add_lags(panel, lags, window):
    """Past demand only: lag_k for each k in lags and the mean of the last `window` periods."""
    panel = panel.copy()
    by = panel.groupby("StockCode")["demand"]
    for lag in lags:
        panel[f"lag_{lag}"] = by.shift(lag)
    panel[f"roll_mean_{window}"] = by.transform(lambda s: s.shift(1).rolling(window).mean())
    return panel.dropna().reset_index(drop=True)



# --- R.3: models and rolling-origin forecasts ---------------------------------

MONTHLY = {"freq": "M", "lags": [1, 2, 3, 12], "window": 3, "season": 12}
WEEKLY = {"freq": "W", "lags": [1, 2, 3, 4, 52], "window": 4, "season": 52}


def lag_features(setup):
    """Names of the lag columns created by add_lags for a MONTHLY or WEEKLY setup."""
    return [f"lag_{lag}" for lag in setup["lags"]] + [f"roll_mean_{setup['window']}"]


def retail_demand_model(kind, lag_cols):
    """'poisson' (log link, log lags) or 'rf' (Random Forest, 500 trees), with the product as a category."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "poisson":
        prep = ColumnTransformer([
            ("lags", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), lag_cols),
            ("product", onehot, ["StockCode"]),
        ])
        model = PoissonRegressor(alpha=1e-4, max_iter=1000)
    elif kind == "rf":
        prep = ColumnTransformer([("product", onehot, ["StockCode"]), ("num", "passthrough", lag_cols)])
        model = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("prep", prep), ("model", model)])



def rolling_forecasts(data, setup, test_periods):
    """One-period-ahead forecasts for each test period, expanding window, five methods."""
    lag_cols = lag_features(setup)
    features = lag_cols + ["StockCode"]
    out = []
    for period in test_periods:
        train, test = data[data["period"] < period], data[data["period"] == period]
        pred = test[["StockCode", "period", "demand"]].copy()
        pred["Naive"] = test["lag_1"]                                   # last period
        pred["Seasonal naive"] = test[f"lag_{setup['season']}"]         # same period last year
        pred["Moving average"] = test[f"roll_mean_{setup['window']}"]
        for kind, name in [("poisson", "Poisson"), ("rf", "Random Forest")]:
            model = retail_demand_model(kind, lag_cols).fit(train[features], train["demand"])
            pred[name] = model.predict(test[features])
        out.append(pred)
    return pd.concat(out, ignore_index=True)