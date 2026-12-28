"""Decision rules that turn model outputs into ERP actions (Phase 2)."""
import numpy as np

# default cost ratios: a missed late delivery costs 1.5–3 times an intervention
DEFAULT_R_LOW = 1.5
DEFAULT_R_HIGH = 3.0

DELAY_ZONES = ("No Action", "Monitor Closely", "Expedite Shipment")


def delay_zone_bounds(r_low=DEFAULT_R_LOW, r_high=DEFAULT_R_HIGH):
    """Probability bounds of the three zones, derived from a range of cost ratios."""
    if not 1 < r_low < r_high:
        raise ValueError("cost ratios must satisfy 1 < r_low < r_high")
    return 1 / r_high, 1 / r_low   # (lower bound, upper bound)


def delay_decision(p, r_low=DEFAULT_R_LOW, r_high=DEFAULT_R_HIGH):
    """Three-zone decision for one probability or an array of probabilities.

    Expedite Shipment: intervening pays off for every r in [r_low, r_high]  (p >= 1/r_low)
    No Action:         intervening pays off for no r in [r_low, r_high]     (p <  1/r_high)
    Monitor Closely:   the decision depends on where the true r lies
    """
    lower, upper = delay_zone_bounds(r_low, r_high)
    p = np.asarray(p, dtype=float)
    zones = np.select([p >= upper, p >= lower], [DELAY_ZONES[2], DELAY_ZONES[1]], default=DELAY_ZONES[0])
    return zones.item() if zones.ndim == 0 else zones



# ---------------------------------------------------------------------------
# Demand decisions (Phase 2.3)
# ---------------------------------------------------------------------------
DEMAND_DECISIONS = ("Reduce Stock", "Maintain", "Increase Stock")


def scaled_errors(actual, forecast, power=0.5):
    """Forecast errors scaled by forecast**power.

    power = 1   → relative errors (same % band for every category)
    power = 0.5 → Poisson-type scaling (error grows with the square root of the level)
    """
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return (actual - forecast) / forecast ** power


def demand_interval(forecast, q_low, q_high, power=0.5):
    """Prediction interval: forecast + quantile × forecast**power."""
    forecast = np.asarray(forecast, dtype=float)
    scale = forecast ** power
    return np.maximum(forecast + q_low * scale, 0), forecast + q_high * scale   # demand cannot be negative


def demand_decision(forecast, baseline, q_low, q_high, power=0.5):
    """Three-zone stock decision relative to the current level (baseline).

    Increase Stock: even the lower bound of the interval is above the current level
    Reduce Stock:   even the upper bound of the interval is below the current level
    Maintain:       the current level lies within the forecast uncertainty
    """
    lower, upper = demand_interval(forecast, q_low, q_high, power)
    baseline = np.asarray(baseline, dtype=float)
    out = np.select([lower > baseline, upper < baseline],
                    [DEMAND_DECISIONS[2], DEMAND_DECISIONS[0]], default=DEMAND_DECISIONS[1])
    return out.item() if out.ndim == 0 else out


def stock_level(forecast, errors, s, power=0.5):
    """Newsvendor stock level: forecast + (s/(1+s) quantile of scaled errors) × forecast**power.

    s = cost of one unit short (lost sale) / cost of one unit in excess (holding).
    """
    forecast = np.asarray(forecast, dtype=float)
    return np.maximum(forecast + np.quantile(errors, s / (1 + s)) * forecast ** power, 0)



# ---------------------------------------------------------------------------
# Cost evaluation of delay policies (Olist, step O.4)
# ---------------------------------------------------------------------------

def intervention_cost(y, intervene, r):
    """Mean cost per order in units of one intervention.

    Same model as the p > 1/r rule: an intervention costs 1 and prevents the delay,
    a late order without intervention costs r.
    """
    y = np.asarray(y, dtype=float)
    intervene = np.asarray(intervene, dtype=bool)
    return float(np.mean(np.where(intervene, 1.0, r * y)))


def top_share(p, share):
    """Flag the given share of orders with the highest risk."""
    p = np.asarray(p, dtype=float)
    k = int(round(share * len(p)))
    flag = np.zeros(len(p), dtype=bool)
    flag[np.argsort(-p, kind="stable")[:k]] = True
    return flag


def best_share(y, p, r):
    """Share of highest-risk orders whose intervention gives the lowest cost (known only in hindsight)."""
    y = np.asarray(y, dtype=float)
    y_sorted = y[np.argsort(-np.asarray(p, dtype=float), kind="stable")]
    n = len(y)
    late_left = y.sum() - np.concatenate([[0.0], np.cumsum(y_sorted)])   # late orders NOT flagged, for k = 0..n
    cost = (np.arange(n + 1) + r * late_left) / n
    return int(cost.argmin()) / n