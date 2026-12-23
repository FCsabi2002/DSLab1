"""Send DataCo order lines to the API for batch scoring (step A.6).

Simulates an ERP system that sends its order lines to the prediction service. The order lines of one month
are taken from DataCo, converted to the API's input format (only information known when the order is placed)
and sent to POST /score-batch. The results can then be read through the CAP service and SAP Analytics Cloud.

Examples (from the repository root):
    python scripts/send_batch.py                                   # local API, 2017-09, 1,000 lines
    python scripts/send_batch.py --n 0                             # all lines of the month
    python scripts/send_batch.py --url https://<app>.cfapps...     # API on SAP BTP
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATA_PATH, load_data     # noqa: E402
from src.features import DELAY_FEATURES       # noqa: E402
from src.service import FIELD_OF_FEATURE      # noqa: E402


def call(url, payload=None):
    """GET (no payload) or POST JSON; returns the decoded JSON response."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{url} returned {e.code}: {e.read().decode()}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach {url}: {e.reason}. Is the API running?")


def order_lines(data_path, month, n, seed):
    df = load_data(data_path)
    lines = df[df["order_date"].dt.to_period("M") == month]
    if lines.empty:
        sys.exit(f"No order lines in {month}")
    if 0 < n < len(lines):
        lines = lines.sample(n, random_state=seed)
    orders = lines[DELAY_FEATURES].rename(columns=FIELD_OF_FEATURE)
    orders["customer_zipcode"] = orders["customer_zipcode"].astype(int)
    orders.insert(0, "record_id", lines["Order Item Id"].astype(int))   # the ERP item number
    return orders.to_dict(orient="records")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000", help="API base address")
    p.add_argument("--month", default="2017-09", help="order month to send (YYYY-MM)")
    p.add_argument("--n", type=int, default=1000, help="number of order lines (0 = all lines of the month)")
    p.add_argument("--seed", type=int, default=42, help="random seed for the sample")
    p.add_argument("--r-low", type=float, default=1.5, help="lower cost ratio for late delivery")
    p.add_argument("--r-high", type=float, default=3.0, help="upper cost ratio for late delivery")
    p.add_argument("--s", type=float, default=3.0, help="cost ratio for the demand stock level")
    p.add_argument("--data", default=str(DATA_PATH), help="path to the DataCo CSV")
    args = p.parse_args()
    url = args.url.rstrip("/")
    try:
        args.month = str(pd.Period(args.month, freq="M"))
    except ValueError:
        sys.exit(f"Invalid month '{args.month}'; use the format YYYY-MM, e.g. 2017-09")

    print(f"API: {call(url + '/health')['status']} at {url}")
    orders = order_lines(args.data, args.month, args.n, args.seed)
    print(f"Sending {len(orders):,} order lines from {args.month} ...")
    result = call(url + "/score-batch", {"orders": orders, "r_low": args.r_low,
                                         "r_high": args.r_high, "s": args.s})
    print(f"Scored {result['order_lines_scored']:,} order lines and "
          f"{result['demand_categories_scored']} demand categories at {result['scored_at']}")

    zones = Counter(r["delay_decision"] for r in call(url + "/scored-results/delay"))
    for zone in ["Expedite Shipment", "Monitor Closely", "No Action"]:
        print(f"  {zone:18s} {zones[zone]:6,} ({zones[zone] / len(orders):.1%})")


if __name__ == "__main__":
    main()