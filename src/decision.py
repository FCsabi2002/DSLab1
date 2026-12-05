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