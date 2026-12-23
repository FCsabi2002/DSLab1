"""Automated tests for the API (step A.4).

Run from the repository root:  python -m pytest tests -v
The tests use the real deployment artefacts in models/ and a temporary results database.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SCORES_DB"] = str(Path(tempfile.mkdtemp()) / "test_scores.db")   # never touch the real results

import pytest                                    # noqa: E402
from fastapi.testclient import TestClient        # noqa: E402

from api.main import app, service                # noqa: E402

client = TestClient(app)

ORDER = {
    "record_id": 1, "customer_zipcode": 725, "order_year": 2017, "order_month": 9, "order_week_day": 2,
    "order_hour": 15, "shipping_mode": "Same Day", "market": "Europe", "order_region": "Western Europe",
    "category_name": "Cleats", "department": "Apparel", "customer_segment": "Consumer", "payment_type": "DEBIT",
}


def post_delay(*orders, **params):
    return client.post("/predict/delay", json={"orders": list(orders), **params})



# ---------------------------------------------------------------- information
def test_health():
    assert client.get("/health").json() == {"status": "running"}


def test_model_info():
    info = client.get("/model-info").json()
    assert "LightGBM" in info["delay_model"]["model"]
    assert info["defaults"] == {"r_low": 1.5, "r_high": 3.0, "s": 3.0}
    # allowed values are shown without the extra spaces of the raw data
    for values in info["allowed_values"].values():
        assert all(v == " ".join(v.split()) for v in values)



# ---------------------------------------------------------------- late delivery
def test_delay_output_is_complete_and_consistent():
    result = post_delay(ORDER).json()[0]
    assert 0 <= result["delay_risk"] <= 1
    assert result["delay_decision"] in {"Expedite Shipment", "Monitor Closely", "No Action"}
    assert result["break_even_cost_ratio"] == pytest.approx(1 / result["delay_risk"], rel=0.02)
    assert len(result["top_factors"]) == 3
    assert result["record_id"] == 1


def test_decision_follows_cost_ratio_bounds():
    """The zone must follow the bounds 1/r_high and 1/r_low for any valid cost ratios."""
    for r_low, r_high in [(1.5, 3.0), (1.2, 2.0), (2.0, 10.0)]:
        for order in [ORDER, {**ORDER, "order_hour": 9}, {**ORDER, "shipping_mode": "Standard Class"}]:
            r = post_delay(order, r_low=r_low, r_high=r_high).json()[0]
            p = r["delay_risk"]
            expected = ("Expedite Shipment" if p >= 1 / r_low
                        else "Monitor Closely" if p >= 1 / r_high else "No Action")
            # risk is rounded to 3 decimals, so skip cases exactly at a bound
            if min(abs(p - 1 / r_low), abs(p - 1 / r_high)) > 0.001:
                assert r["delay_decision"] == expected


def test_same_day_noon_cut_off():
    """Step 3.2: the same Same Day order is high-risk in the afternoon and low-risk in the morning."""
    afternoon, morning = post_delay(ORDER, {**ORDER, "order_hour": 9}).json()
    assert afternoon["delay_risk"] > 0.5 > morning["delay_risk"]


def test_text_matching_ignores_case_and_spaces():
    a = post_delay(ORDER).json()[0]
    b = post_delay({**ORDER, "order_region": "  western EUROPE ", "shipping_mode": "same day"}).json()[0]
    assert a["delay_risk"] == b["delay_risk"]


@pytest.mark.parametrize("bad_request", [
    {"orders": [{**ORDER, "shipping_mode": "Mars Express"}]},      # unknown category value
    {"orders": [{**ORDER, "order_hour": 25}]},                      # out of range
    {"orders": [{k: v for k, v in ORDER.items() if k != "market"}]},  # missing field
    {"orders": [ORDER], "r_low": 3, "r_high": 2},                   # invalid cost ratios
    {"orders": []},                                                 # empty request
])
def test_invalid_delay_requests_are_rejected(bad_request):
    assert client.post("/predict/delay", json=bad_request).status_code == 422


# ---------------------------------------------------------------- demand
def test_demand_forecast_for_all_categories():
    results = client.post("/predict/demand", json={"s": 3}).json()
    assert len(results) == len(service.categories)
    for r in results:
        assert r["forecast_month"] == str(service.next_month)
        assert 0 <= r["interval_low"] <= r["predicted_demand"] <= r["interval_high"]
        assert r["inventory_decision"] in {"Increase Stock", "Maintain", "Reduce Stock"}


def test_stock_level_grows_with_shortage_cost():
    """Newsvendor: the more expensive a shortage (larger s), the more stock is recommended."""
    cat = service.categories[0]
    levels = [client.post("/predict/demand", json={"categories": [cat], "s": s}).json()[0]["stock_level"]
              for s in [0.5, 1, 3, 10]]
    assert levels == sorted(levels)


@pytest.mark.parametrize("bad_request", [{"categories": ["Spaceships"]}, {"s": 0}, {"s": -1}])
def test_invalid_demand_requests_are_rejected(bad_request):
    assert client.post("/predict/demand", json=bad_request).status_code == 422



# ---------------------------------------------------------------- batch and stored results
def test_score_batch_and_stored_results():
    response = client.post("/score-batch", json={"orders": [ORDER, {**ORDER, "record_id": None}], "s": 3}).json()
    assert response["order_lines_scored"] == 2
    delay = client.get("/scored-results/delay").json()
    demand = client.get("/scored-results/demand").json()
    assert [row["record_id"] for row in delay] == [1, 2]
    assert {"top_factor_1", "explanation", "r_low", "r_high", "scored_at"} <= set(delay[0])
    assert "top_factors" not in delay[0]                       # flat rows for the CAP service
    assert len(demand) == len(service.categories)
    assert "demand_level_contribution" in demand[0]


# ---------------------------------------------------------------- demand actuals (changes state, so restore it)
def test_demand_actuals():
    history = service.history.copy()
    try:
        month = str(service.next_month)
        actuals = {c: 100.0 for c in service.categories}
        assert client.post("/demand/actuals", json={"month": "2030-01", "actuals": actuals}).status_code == 422
        assert client.post("/demand/actuals", json={"month": month, "actuals": {}}).status_code == 422
        ok = client.post("/demand/actuals", json={"month": month, "actuals": actuals}).json()
        assert ok["next_forecast_month"] != month
    finally:
        service.history = history