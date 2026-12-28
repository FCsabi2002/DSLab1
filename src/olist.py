"""Olist data preparation for external validation (step O.2).

Builds one row per delivered order with a late-delivery label and features known when the order is placed.

Leakage audit (columns NOT used as features, because they are only known after the order is placed):
- order_approved_at, order_delivered_carrier_date, order_delivered_customer_date (the last one defines the label)
- order_status (used only to select delivered orders)
- all review columns (written after delivery)
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLIST_DIR = PROJECT_ROOT / "data" / "olist"

PERIOD_START, PERIOD_END = "2017-01", "2018-08"     # step O.1: 2016 has almost no orders, later orders are not delivered

OLIST_NUMERIC = [
    "promised_days", "handling_days", "purchase_hour", "purchase_weekday", "purchase_month",
    "n_items", "n_sellers", "price_total", "freight_total", "freight_ratio",
    "weight_kg", "volume_l", "distance_km", "payment_installments",
]
OLIST_CATEGORICAL = ["customer_state", "seller_state", "same_state", "main_category", "payment_type"]
OLIST_FEATURES = OLIST_NUMERIC + OLIST_CATEGORICAL
OLIST_TARGET = "late"


def load_tables(folder=OLIST_DIR):
    """All Olist CSV files as a dict with short names, e.g. 'orders', 'order_items'."""
    folder = Path(folder)
    return {f.stem.replace("olist_", "").replace("_dataset", ""): pd.read_csv(f)
            for f in sorted(folder.glob("*.csv"))}


def _haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def build_orders(t, start=PERIOD_START, end=PERIOD_END):
    """One row per delivered order (purchase month in [start, end]) with label and order-time features."""
    o = t["orders"].copy()
    for c in ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]:
        o[c] = pd.to_datetime(o[c])

    # label: delivered orders only (cancelled/unavailable orders are neither late nor on time, step O.1)
    o = o[(o["order_status"] == "delivered") & o["order_delivered_customer_date"].notna()]
    o["period"] = o["order_purchase_timestamp"].dt.to_period("M")
    o = o[(o["period"] >= start) & (o["period"] <= end)].copy()
    purchase_day = o["order_purchase_timestamp"].dt.normalize()
    o[OLIST_TARGET] = (o["order_delivered_customer_date"].dt.normalize()
                       > o["order_estimated_delivery_date"].dt.normalize()).astype(int)

    # promised time and purchase time (shown / known at purchase)
    o["promised_days"] = (o["order_estimated_delivery_date"].dt.normalize() - purchase_day).dt.days
    o["purchase_hour"] = o["order_purchase_timestamp"].dt.hour
    o["purchase_weekday"] = o["order_purchase_timestamp"].dt.weekday
    o["purchase_month"] = o["order_purchase_timestamp"].dt.month
    
    # items: value, freight, size, sellers, main category (category of the most expensive item)
    items = t["order_items"].merge(t["products"], on="product_id", how="left")
    if "product_category_name_translation" in t:
        items = items.merge(t["product_category_name_translation"], on="product_category_name", how="left")
        items["category"] = items["product_category_name_english"].fillna(items["product_category_name"])
    else:
        items["category"] = items["product_category_name"]
    items["category"] = items["category"].fillna("unknown")
    items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"])
    items["volume_l"] = items["product_length_cm"] * items["product_height_cm"] * items["product_width_cm"] / 1000
    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        weight_kg=("product_weight_g", lambda w: w.sum(min_count=1) / 1000),
        volume_l=("volume_l", lambda v: v.sum(min_count=1)),
        shipping_limit=("shipping_limit_date", "max"),
    )
    main = (items.sort_values("price", ascending=False).drop_duplicates("order_id")
            .set_index("order_id")[["seller_id", "category"]].rename(columns={"category": "main_category"}))
    o = o.join(agg, on="order_id").join(main, on="order_id")
    o["freight_ratio"] = o["freight_total"] / o["price_total"]
    # time the seller has to hand the order over to the carrier (set at purchase)
    o["handling_days"] = (o["shipping_limit"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400

    
    # locations: customer and main seller, distance between their zip prefixes
    o = o.merge(t["customers"][["customer_id", "customer_zip_code_prefix", "customer_state"]],
                on="customer_id", how="left")
    o = o.merge(t["sellers"][["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
    o["same_state"] = np.where(o["customer_state"] == o["seller_state"], "yes", "no")
    if "geolocation" in t:
        g = t["geolocation"]
        g = g[g["geolocation_lat"].between(-34, 6) & g["geolocation_lng"].between(-74, -32)]  # Brazil only (bad points exist)
        geo = g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
        c = geo.reindex(o["customer_zip_code_prefix"]).to_numpy()
        s = geo.reindex(o["seller_zip_code_prefix"]).to_numpy()
        o["distance_km"] = _haversine_km(c[:, 0], c[:, 1], s[:, 0], s[:, 1])
    else:
        o["distance_km"] = np.nan

    # payment: type with the largest value, maximum number of installments
    pay = t["order_payments"]
    main_pay = (pay.sort_values("payment_value", ascending=False).drop_duplicates("order_id")
                .set_index("order_id")["payment_type"])
    o = o.join(main_pay, on="order_id").join(
        pay.groupby("order_id")["payment_installments"].max(), on="order_id")
    o["payment_type"] = o["payment_type"].fillna("unknown")

    cols = ["order_id", "order_purchase_timestamp", "period", OLIST_TARGET] + OLIST_FEATURES
    return o[cols].sort_values("order_purchase_timestamp", kind="stable").reset_index(drop=True)



# --- O.3: rolling-origin evaluation of delay models -------------------------

def rolling_origin_orders(df, first_test, last_test, gap=1, period_col="period"):
    """Yield (test_month, train_index, test_index), expanding window with a label gap.

    The label of an order is known only after delivery, so when forecasting month m the most
    recent months are not fully labelled yet. With gap=1 the model is trained on months <= m-2.
    """
    for month in pd.period_range(first_test, last_test, freq="M"):
        train_idx = df.index[df[period_col] < month - gap]
        test_idx = df.index[df[period_col] == month]
        yield month, train_idx, test_idx


def route_rate(train, test, prior=50):
    """Baseline: smoothed historical late rate of the route (seller state -> customer state).

    Routes with few orders are pulled toward the overall rate (prior = pseudo-count of orders).
    """
    overall = train[OLIST_TARGET].mean()
    keys = ["seller_state", "customer_state"]
    stats = train.groupby(keys)[OLIST_TARGET].agg(["sum", "count"])
    rate = (stats["sum"] + prior * overall) / (stats["count"] + prior)
    return test.join(rate.rename("rate"), on=keys)["rate"].fillna(overall).to_numpy()



def olist_preprocessor(linear=False, numeric=None, categorical=None):
    """One-hot for categories (rare levels grouped); numeric as is (trees) or rank-normalised (LR).

    For logistic regression the numeric features are imputed with the median and mapped to a normal
    distribution by rank (QuantileTransformer): this removes skew and outliers such as handling_days = 1052.
    LightGBM handles missing values and outliers itself. By default all Olist features are used.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

    numeric = OLIST_NUMERIC if numeric is None else numeric
    categorical = OLIST_CATEGORICAL if categorical is None else categorical
    num_step = (make_pipeline(SimpleImputer(strategy="median"),
                              QuantileTransformer(output_distribution="normal", random_state=0))
                if linear else "passthrough")
    return ColumnTransformer([
        ("num", num_step, numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False),
         categorical),
    ])


def olist_model(kind, features=None, **params):
    """'logreg' or 'lightgbm' as one sklearn Pipeline (preprocessing + model).

    features: optional subset of OLIST_FEATURES (e.g. for a sensitivity check without one feature).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    features = OLIST_FEATURES if features is None else features
    numeric = [f for f in OLIST_NUMERIC if f in features]
    categorical = [f for f in OLIST_CATEGORICAL if f in features]
    if kind == "logreg":
        model = LogisticRegression(max_iter=2000, **params)
    elif kind == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=42, verbose=-1, **params)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    prep = olist_preprocessor(linear=kind == "logreg", numeric=numeric, categorical=categorical)
    return Pipeline([("prep", prep), ("model", model)])



# --- O.5: monthly demand per category ----------------------------------------

OLIST_DEMAND_LAGS = [1, 2, 3]          # no lag_12: only 20 months of data
OLIST_DEMAND_LAG_FEATURES = [f"lag_{lag}" for lag in OLIST_DEMAND_LAGS] + ["roll_mean_3"]
OLIST_DEMAND_FEATURES = OLIST_DEMAND_LAG_FEATURES + ["Category Name"]   # no calendar month (step O.4b)


def olist_demand_panel(t, start=PERIOD_START, end=PERIOD_END, min_units=20):
    """Items ordered per category and purchase month, in the DataCo panel format.

    Demand = every ordered item, whatever happened to the order later (cancelled or unavailable orders
    were still demand). Only categories with at least min_units items in EVERY month are kept,
    like complete_only on DataCo, so that lag features are always available and stable.
    """
    o = t["orders"][["order_id", "order_purchase_timestamp"]].copy()
    o["period"] = pd.to_datetime(o["order_purchase_timestamp"]).dt.to_period("M")
    items = (t["order_items"][["order_id", "product_id"]]
             .merge(o[["order_id", "period"]], on="order_id")
             .merge(t["products"][["product_id", "product_category_name"]], on="product_id", how="left"))
    if "product_category_name_translation" in t:
        items = items.merge(t["product_category_name_translation"], on="product_category_name", how="left")
        items["Category Name"] = items["product_category_name_english"].fillna(items["product_category_name"])
    else:
        items["Category Name"] = items["product_category_name"]
    items["Category Name"] = items["Category Name"].fillna("unknown")
    items = items[(items["period"] >= start) & (items["period"] <= end)]

    wide = items.groupby(["Category Name", "period"]).size().unstack(fill_value=0)
    keep = wide.index[(wide >= min_units).all(axis=1)]
    panel = wide.loc[keep].stack().rename("demand").reset_index()
    return panel.sort_values(["Category Name", "period"]).reset_index(drop=True)



def olist_demand_model(kind):
    """'poisson' (log link, log lags) or 'rf' (Random Forest, 500 trees), as on DataCo."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "poisson":
        prep = ColumnTransformer([
            ("lags", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), OLIST_DEMAND_LAG_FEATURES),
            ("cat", onehot, ["Category Name"]),
        ])
        model = PoissonRegressor(alpha=1e-4, max_iter=1000)
    elif kind == "rf":
        prep = ColumnTransformer([("cat", onehot, ["Category Name"]), ("num", "passthrough", OLIST_DEMAND_LAG_FEATURES)])
        model = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("prep", prep), ("model", model)])