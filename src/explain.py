"""SHAP-based explanations for the late delivery and demand models (Phase 3)."""
import numpy as np
import pandas as pd
import xgboost as xgb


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


def xgb_shap_values(pipeline, X):
    """Exact TreeSHAP values of an XGBoost pipeline, using XGBoost's built-in implementation.

    Returns (shap_values, base_values, transformed_names). Values are in log-odds units:
    base + sum of SHAP values = log-odds of the predicted late probability.
    """
    Xt = pipeline.named_steps["prep"].transform(X)
    contrib = pipeline.named_steps["model"].get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    return contrib[:, :-1], contrib[:, -1], transformed_feature_names(pipeline)


def group_shap(shap_values, transformed_names, original_features):
    """Sum the SHAP values of the columns that belong to the same original feature (additivity)."""
    mapping = original_feature_map(transformed_names, original_features)
    df = pd.DataFrame(shap_values, columns=transformed_names)
    grouped = df.T.groupby(df.columns.map(mapping)).sum().T
    return grouped[[f for f in original_features if f in grouped.columns]]