"""SHAP-based explanations for the late delivery and demand models (Phase 3)."""
import numpy as np
import pandas as pd


def transformed_feature_names(pipeline):
    """Column names after preprocessing (e.g. one-hot columns)."""
    return list(pipeline.named_steps["prep"].get_feature_names_out())


def original_feature_map(transformed_names, original_features):
    """Map each transformed column (e.g. 'cat__Shipping Mode_First Class') to its original feature."""
    by_length = sorted(original_features, key=len, reverse=True)   # longest first, to avoid prefix clashes
    mapping = {}
    for name in transformed_names:
        rest = name.split("__", 1)[-1]
        mapping[name] = next((f for f in by_length if rest == f or rest.startswith(f + "_")), rest)
    return mapping


def gbm_shap_values(pipeline, X):
    """Exact TreeSHAP values for an XGBoost or LightGBM classifier pipeline, using the library's own implementation.

    Returns (shap_values, base_values, transformed_names). Values are in log-odds units:
    base + sum of SHAP values = log-odds of the predicted late probability.
    """
    Xt = pipeline.named_steps["prep"].transform(X)
    model = pipeline.named_steps["model"]
    if hasattr(model, "get_booster"):                      # XGBoost
        import xgboost as xgb                              # only needed for XGBoost models
        contrib = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    else:                                                  # LightGBM
        contrib = model.predict(Xt, pred_contrib=True)
    return contrib[:, :-1], contrib[:, -1], transformed_feature_names(pipeline)


xgb_shap_values = gbm_shap_values   # old name kept, so earlier notebooks still run


def group_shap(shap_values, transformed_names, original_features):
    """Sum the SHAP values of the columns that belong to the same original feature (additivity)."""
    mapping = original_feature_map(transformed_names, original_features)
    df = pd.DataFrame(shap_values, columns=transformed_names)
    grouped = df.T.groupby(df.columns.map(mapping)).sum().T
    return grouped[[f for f in original_features if f in grouped.columns]]


    

# ---------------------------------------------------------------------------
# Local explanations (Phase 3.2)
# ---------------------------------------------------------------------------
def delay_contributions(pipeline, X, original_features):
    """Grouped SHAP values (log-odds), average probability and predicted probability per row."""
    shap_vals, base, names = xgb_shap_values(pipeline, X)
    grouped = group_shap(shap_vals, names, original_features)
    grouped.index = X.index
    p = 1 / (1 + np.exp(-(base + shap_vals.sum(axis=1))))
    p_base = 1 / (1 + np.exp(-base))
    return grouped, pd.Series(p_base, index=X.index), pd.Series(p, index=X.index)


def to_probability_points(grouped, p_base, p):
    """Express contributions in percentage points.

    The total change p − p_base is distributed over the features in proportion to their log-odds SHAP
    values, so the points add up exactly to the total change. This is a presentation aid: the exact
    attributions are the log-odds SHAP values.
    """
    total = grouped.sum(axis=1)
    share = grouped.div(total.where(total.abs() > 1e-9), axis=0).fillna(0)
    return share.mul(p - p_base, axis=0) * 100


def explain_delay(pipeline, X, original_features, top_k=3, r_low=1.5, r_high=3.0):
    """Late risk, three-zone decision and the top_k factors (in percentage points) for each row of X."""
    from src.decision import delay_decision

    grouped, p_base, p = delay_contributions(pipeline, X, original_features)
    points = to_probability_points(grouped, p_base, p)
    rows = []
    for idx in X.index:
        top = points.loc[idx].abs().sort_values(ascending=False).index[:top_k]
        factors = [{"feature": f, "value": X.at[idx, f], "points": round(float(points.at[idx, f]), 1)}
                   for f in top]
        text = "; ".join(f"{d['feature']} = {d['value']} ({d['points']:+.1f} pp)" for d in factors)
        rows.append({
            "index": idx,
            "late_probability": round(float(p[idx]), 3),
            "decision": delay_decision(p[idx], r_low, r_high),
            "top_factors": factors,
            "explanation": f"Late risk {p[idx]:.0%} (average {p_base[idx]:.0%}). Main factors: {text}.",
        })
    return pd.DataFrame(rows).set_index("index")

    

# ---------------------------------------------------------------------------
# Demand model explanations (Phase 3.3)
# ---------------------------------------------------------------------------

DEMAND_SHAP_GROUPS = {
    "Recent months (lags 1-3, 3-month mean)": ["lag_1", "lag_2", "lag_3", "roll_mean_3"],
    "Same month last year (lag 12)": ["lag_12"],
    "Calendar month": ["month"],
    "Category": ["Category Name"],
}


def tree_shap_values(pipeline, X):
    """Exact TreeSHAP values for a scikit-learn tree ensemble pipeline (e.g. Random Forest).

    Returns (shap_values, base_values, transformed_names), in the units of the target (here: units of demand).
    """
    import shap

    Xt = pipeline.named_steps["prep"].transform(X)
    if hasattr(Xt, "toarray"):          # sparse one-hot output → dense array
        Xt = Xt.toarray()
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = explainer.shap_values(Xt)
    base = np.full(len(Xt), float(np.ravel(explainer.expected_value)[0]))
    return values, base, transformed_feature_names(pipeline)


def group_features(by_feature, groups=DEMAND_SHAP_GROUPS):
    """Sum feature-level SHAP values into interpretable groups (valid because SHAP values are additive)."""
    return pd.DataFrame({g: by_feature[[f for f in fs if f in by_feature.columns]].sum(axis=1)
                         for g, fs in groups.items()})


def explain_demand(pipeline, X, original_features, groups=DEMAND_SHAP_GROUPS, top_k=3):
    """Forecast and the contribution (in units) of each feature group, for each row of X."""
    values, base, names = tree_shap_values(pipeline, X)
    by_feature = group_shap(values, names, original_features)
    by_feature.index = X.index
    by_group = group_features(by_feature, groups)
    forecast = base + values.sum(axis=1)
    rows = []
    for i, idx in enumerate(X.index):
        top = by_group.loc[idx].abs().sort_values(ascending=False).index[:top_k]
        text = "; ".join(f"{g} ({by_group.at[idx, g]:+,.0f} units)" for g in top)
        rows.append({
            "index": idx,
            "forecast": round(float(forecast[i]), 1),
            "contributions": {g: round(float(by_group.at[idx, g]), 1) for g in by_group.columns},
            "explanation": (f"Forecast {forecast[i]:,.0f} units "
                            f"(average across categories {base[i]:,.0f}). Main drivers: {text}."),
        })
    return pd.DataFrame(rows).set_index("index")