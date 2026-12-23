"""Scoring service used by the API (step A.2).

Loads the deployment artefacts once and turns model outputs into ERP decisions with explanations:
- late delivery: probability, three-zone decision (step 2.2), break-even cost ratio, top factors (step 3.2)
- demand: next-month forecast, approximate 90% interval, stock decision and newsvendor stock level (step 2.3),
  contribution of the demand level, category and calendar month (step 3.3)

The functions take and return plain Python objects (lists of dicts), so they can be used from the API,
from notebooks and from tests in the same way.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.decision import (DEFAULT_R_HIGH, DEFAULT_R_LOW, delay_decision, delay_zone_bounds,
                          demand_decision, demand_interval, stock_level)
from src.explain import (delay_contributions, group_features, group_shap, to_probability_points,
                         tree_shap_values)
from src.features import DELAY_CATEGORICAL, DELAY_FEATURES, DEMAND_FEATURES

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# API field names (snake_case) → column names used by the model
DELAY_FIELDS = {
    "customer_zipcode": "Customer Zipcode",
    "order_year": "order_year",
    "order_month": "order_month",
    "order_week_day": "order_week_day",
    "order_hour": "order_hour",
    "shipping_mode": "Shipping Mode",
    "market": "Market",
    "order_region": "Order Region",
    "category_name": "Category Name",
    "department": "Department Name",
    "customer_segment": "Customer Segment",
    "payment_type": "Type",
}
FIELD_OF_FEATURE = {v: k for k, v in DELAY_FIELDS.items()}

# For users, the two demand-level groups of step 3.3 are combined, because their split is not stable over time (3.4)
USER_DEMAND_GROUPS = {
    "Demand level (recent months and same month last year)": ["lag_1", "lag_2", "lag_3", "roll_mean_3", "lag_12"],
    "Category": ["Category Name"],
    "Calendar month": ["month"],
}

NEAR_BOUNDARY = 0.02   # probabilities within 2 percentage points of a zone bound are flagged

def _plain(value):
    """numpy scalar → plain Python value (JSON-serialisable); whole floats such as 95823.0 → 95823."""
    value = value.item() if hasattr(value, "item") else value
    return int(value) if isinstance(value, float) and value.is_integer() else value

def _clean(value):
    """Plain value, with the extra spaces of the raw DataCo text values removed ('West of USA ' → 'West of USA')."""
    value = _plain(value)
    return " ".join(value.split()) if isinstance(value, str) else value

def _normalise(value):
    """Ignore case and extra spaces when matching text, e.g. 'West of USA' ↔ 'West of USA '."""
    return " ".join(str(value).split()).lower()

class ScoringService:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        self.delay_model = joblib.load(models_dir / "delay_model.pkl")
        self.demand_model = joblib.load(models_dir / "demand_model.pkl")
        self.delay_meta = json.loads((models_dir / "delay_model_meta.json").read_text())
        self.demand_meta = json.loads((models_dir / "demand_model_meta.json").read_text())
        self.history = pd.read_csv(models_dir / "demand_history.csv")
        self.errors = np.asarray(self.demand_meta["scaled_errors"], dtype=float)
        self.q_low = self.demand_meta["interval_90"]["q_low"]
        self.q_high = self.demand_meta["interval_90"]["q_high"]
        # categories seen in training, per categorical feature (unknown values would be silently ignored)
        encoder = self.delay_model.named_steps["prep"].named_transformers_["cat"]
        self.delay_categories = {f: set(map(str, c)) for f, c in zip(DELAY_CATEGORICAL, encoder.categories_)}
        # normalised text → the exact value seen in training, per categorical feature
        self.delay_lookup = {f: {_normalise(v): v for v in vals} for f, vals in self.delay_categories.items()}
    
    # ------------------------------------------------------------------ late delivery
    def score_delay(self, orders, r_low=DEFAULT_R_LOW, r_high=DEFAULT_R_HIGH, top_k=3):
        """Score order lines. `orders` is a list of dicts with the keys of DELAY_FIELDS."""
        lower, upper = delay_zone_bounds(r_low, r_high)          # raises ValueError for invalid ratios
        X = pd.DataFrame(orders).rename(columns=DELAY_FIELDS)[DELAY_FEATURES]
        for f in DELAY_CATEGORICAL:
            mapped = X[f].map(lambda v: self.delay_lookup[f].get(_normalise(v)))
            unknown = sorted(X.loc[mapped.isna(), f].astype(str).unique())
            if unknown:
                raise ValueError(f"unknown {FIELD_OF_FEATURE[f]}: {unknown}; "
                                 f"allowed: {self.allowed_values()[FIELD_OF_FEATURE[f]]}")
            X[f] = mapped
        grouped, p_base, p = delay_contributions(self.delay_model, X, DELAY_FEATURES)
        points = to_probability_points(grouped, p_base, p)
        zones = np.atleast_1d(delay_decision(p.to_numpy(), r_low, r_high))

        results = []
        for i, idx in enumerate(X.index):
            prob = float(p[idx])
            top = points.loc[idx].abs().sort_values(ascending=False).index[:top_k]
            factors = [{"feature": FIELD_OF_FEATURE[f], "value": _clean(X.at[idx, f]),
                        "points": round(float(points.at[idx, f]), 1)} for f in top]
            text = "; ".join(f"{d['feature']} = {d['value']} ({d['points']:+.1f} pp)" for d in factors)
            results.append({
                # input values in their standard form, e.g. "west of usa" → "West of USA"
                "input": {FIELD_OF_FEATURE[f]: _clean(X.at[idx, f]) for f in DELAY_FEATURES},
                "delay_risk": round(prob, 3),
                "delay_decision": str(zones[i]),
                # intervening on this line pays off when a missed delay costs more than this many interventions
                "break_even_cost_ratio": round(1 / prob, 2) if prob > 0 else None,
                "near_zone_boundary": bool(min(abs(prob - lower), abs(prob - upper)) < NEAR_BOUNDARY),
                "top_factors": factors,
                "explanation": (f"Late risk {prob:.0%} (model baseline {float(p_base[idx]):.0%}): {zones[i]}. "
                                f"Main factors: {text}."),
            })
        return results

    def allowed_values(self):
        """Allowed values of the categorical order fields, without the extra spaces of the raw data."""
        return {FIELD_OF_FEATURE[f]: sorted(" ".join(v.split()) for v in vals)
                for f, vals in self.delay_categories.items()}

    # ------------------------------------------------------------------ demand
    @property
    def categories(self):
        return sorted(self.history["Category Name"].unique())

    @property
    def next_month(self):
        return pd.Period(self.history["period"].max(), freq="M") + 1

    def _next_month_features(self, category):
        s = (self.history[self.history["Category Name"] == category]
             .sort_values("period")["demand"].to_numpy(dtype=float))
        if len(s) < 12:
            raise ValueError(f"{category}: at least 12 months of history are needed")
        return {"lag_1": s[-1], "lag_2": s[-2], "lag_3": s[-3], "lag_12": s[-12],
                "roll_mean_3": s[-3:].mean(), "month": self.next_month.month, "Category Name": category}

    def score_demand(self, categories=None, s=3.0):
        """Forecast next month's demand for the given categories (default: all).

        s = cost of one unit short / cost of one unit in excess (newsvendor stock level).
        """
        if s <= 0:
            raise ValueError("s must be positive")
        cats = self.categories if categories is None else list(categories)
        unknown = sorted(set(cats) - set(self.categories))
        if unknown:
            raise ValueError(f"unknown categories: {unknown}")

        X = pd.DataFrame([self._next_month_features(c) for c in cats])[DEMAND_FEATURES]
        forecast = self.demand_model.predict(X)
        values, base, names = tree_shap_values(self.demand_model, X)
        contrib = group_features(group_shap(values, names, DEMAND_FEATURES), USER_DEMAND_GROUPS)
        low, high = demand_interval(forecast, self.q_low, self.q_high)
        current = X["roll_mean_3"].to_numpy()
        decisions = np.atleast_1d(demand_decision(forecast, current, self.q_low, self.q_high))
        stock = stock_level(forecast, self.errors, s)
        month = str(self.next_month)

        results = []
        for i, cat in enumerate(cats):
            parts = {g: round(float(contrib.iloc[i][g]), 1) for g in contrib.columns}
            text = "; ".join(f"{g} {v:+,.0f} units" for g, v in
                             sorted(parts.items(), key=lambda kv: -abs(kv[1])))
            results.append({
                "category_name": cat,
                "forecast_month": month,
                "predicted_demand": round(float(forecast[i]), 1),
                "interval_low": round(float(low[i]), 1),
                "interval_high": round(float(high[i]), 1),
                "current_level": round(float(current[i]), 1),
                "inventory_decision": str(decisions[i]),
                "cost_ratio_s": s,
                "stock_level": round(float(stock[i]), 1),
                "contributions": parts,
                "explanation": (f"Forecast {forecast[i]:,.0f} units for {month} "
                                f"(average across categories {base[i]:,.0f}). {text}. "
                                f"Current level {current[i]:,.0f} units; approximate 90% range "
                                f"{low[i]:,.0f}–{high[i]:,.0f}: {decisions[i]}."),
            })
        return results

    def add_demand_actuals(self, month, actuals):
        """Append actual demand for the next month (as an ERP would after month end). Returns the new forecast month."""
        month = pd.Period(month, freq="M")
        if month != self.next_month:
            raise ValueError(f"actuals must be for {self.next_month}, got {month}")
        missing = sorted(set(self.categories) - set(actuals))
        if missing:
            raise ValueError(f"actuals missing for: {missing}")
        new = pd.DataFrame({"Category Name": self.categories, "period": str(month),
                            "demand": [float(actuals[c]) for c in self.categories]})
        self.history = pd.concat([self.history, new], ignore_index=True)
        return str(self.next_month)