"""SCMS delivery history: data preparation for external validation of the delay model (step S.2).

Rows used (step S.1): lines fulfilled from a regional distribution centre (RDC) with scheduled delivery
2010-01 to 2015-03. Direct Drop lines and earlier years are excluded because their scheduled date was set to
the delivered date (85-99% exact matches); later lines are excluded because of censoring at the data cut.

Leakage audit (NOT used as features):
- Delivered to Client Date (defines the label), Delivery Recorded Date (after delivery)
- Weight (known at dispatch), Freight Cost and Line Item Insurance (known after shipping)
- identifiers: ID, PQ #, PO / SO #, ASN/DN # (the shipment number is used only to cluster the bootstrap)
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCMS_FILE = PROJECT_ROOT / "data" / "scms" / "SCMS_Delivery_History_Dataset.csv"

PERIOD_START, PERIOD_END = "2010-01-01", "2015-03-31"

SCMS_NUMERIC = ["pq_lead_days", "log_quantity", "log_value", "log_pack_price", "unit_of_measure"]
SCMS_CATEGORICAL = ["country", "shipment_mode", "sub_classification",
                    "dosage_form", "molecule", "first_line"]
SCMS_FEATURES = SCMS_NUMERIC + SCMS_CATEGORICAL
SCMS_TARGET = "late"


def load_raw(path=SCMS_FILE):
    """The SCMS CSV as published (latin-1 fallback for old exports)."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def _date(s):
    """Parse dates such as '2-Jun-06'; text values ('Pre-PQ Process', 'N/A - From RDC') become NaT."""
    return pd.to_datetime(s, errors="coerce", format="mixed")

    

def build_lines(raw, start=PERIOD_START, end=PERIOD_END):
    """One row per RDC shipment line in the period, with label, quarter, shipment id and order-time features."""
    scheduled = _date(raw["Scheduled Delivery Date"])
    keep = (raw["Fulfill Via"] == "From RDC") & (scheduled >= start) & (scheduled <= end)
    r = raw[keep]
    scheduled = scheduled[keep]
    delivered = _date(r["Delivered to Client Date"])

    df = pd.DataFrame({
        "line_id": r["ID"],
        "shipment": r["ASN/DN #"],
        "scheduled": scheduled,
        "period": scheduled.dt.to_period("Q"),
        SCMS_TARGET: (delivered.dt.normalize() > scheduled.dt.normalize()).astype(int),
        # time between the price quote sent to the client and the scheduled delivery (known before the order)
        "pq_lead_days": (scheduled - _date(r["PQ First Sent to Client Date"])).dt.days,
        "log_quantity": np.log1p(r["Line Item Quantity"].clip(lower=0)),
        "log_value": np.log1p(r["Line Item Value"].clip(lower=0)),
        "log_pack_price": np.log1p(r["Pack Price"].clip(lower=0)),
        "unit_of_measure": r["Unit of Measure (Per Pack)"],
        "country": r["Country"],
        "shipment_mode": r["Shipment Mode"].fillna("unknown"),
        "product_group": r["Product Group"],
        "sub_classification": r["Sub Classification"],
        "dosage_form": r["Dosage Form"],
        "molecule": r["Molecule/Test Type"],
        "first_line": r["First Line Designation"],
    })
    return df.sort_values(["scheduled", "line_id"], kind="stable").reset_index(drop=True)



# --- S.3: rolling-origin evaluation by quarter --------------------------------

def rolling_origin_quarters(df, first_test, last_test, gap=1):
    """Yield (test_quarter, train_index, test_index): expanding window, trained on quarters <= q-1-gap."""
    for q in pd.period_range(first_test, last_test, freq="Q"):
        yield q, df.index[df["period"] < q - gap], df.index[df["period"] == q]


def group_rate(train, test, keys=("country", "shipment_mode"), prior=20):
    """Baseline: smoothed historical late rate of the group (default: country x shipment mode)."""
    keys = list(keys)
    overall = train[SCMS_TARGET].mean()
    stats = train.groupby(keys)[SCMS_TARGET].agg(["sum", "count"])
    rate = (stats["sum"] + prior * overall) / (stats["count"] + prior)
    return test.join(rate.rename("rate"), on=keys)["rate"].fillna(overall).to_numpy()


def scms_model(kind, features=None, **params):
    """'logreg' or 'lightgbm' Pipeline; same preprocessing idea as the Olist models (step O.3)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

    features = SCMS_FEATURES if features is None else features
    numeric = [f for f in SCMS_NUMERIC if f in features]
    categorical = [f for f in SCMS_CATEGORICAL if f in features]
    if kind == "logreg":
        num_step = make_pipeline(SimpleImputer(strategy="median"),
                                 QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=0))
        model = LogisticRegression(max_iter=2000, **params)
    elif kind == "lightgbm":
        from lightgbm import LGBMClassifier
        num_step = "passthrough"
        model = LGBMClassifier(random_state=42, verbose=-1, **params)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    prep = ColumnTransformer([
        ("num", num_step, numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
         categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])