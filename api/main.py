"""Supply Chain Decision Support API (step A.3).

Serves the final models with cost-based decisions and SHAP explanations:
- late delivery per order line (LightGBM, steps 1.5, 2.2, 3.2)
- demand per category for the next month (Random Forest, steps 2.3, 3.3)

All scoring logic lives in src/service.py; this file only defines the HTTP interface and stores
batch results for the CAP service. Run locally from the repository root:
    uvicorn api.main:app --reload
"""
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision import DEFAULT_R_HIGH, DEFAULT_R_LOW   # noqa: E402
from src.service import MODELS_DIR, ScoringService        # noqa: E402

DB_FILE = Path(os.environ.get("SCORES_DB", ROOT / "api" / "predictions.db"))

app = FastAPI(title="Supply Chain Decision Support API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

service = ScoringService(os.environ.get("MODELS_DIR", MODELS_DIR))   # loads the models once, at start-up

# ============================================================
# Input schemas
# ============================================================
class OrderLine(BaseModel):
    """One order line, with information known when the order is placed."""
    record_id: Optional[int] = Field(None, description="Identifier echoed in the result (e.g. the ERP item number)")
    customer_zipcode: int = Field(0, ge=0)
    order_year: int = Field(..., ge=2000, le=2100)
    order_month: int = Field(..., ge=1, le=12)
    order_week_day: int = Field(..., ge=0, le=6, description="0 = Monday")
    order_hour: int = Field(..., ge=0, le=23)
    shipping_mode: str
    market: str
    order_region: str
    category_name: str
    department: str
    customer_segment: str
    payment_type: str


class DelayRequest(BaseModel):
    orders: list[OrderLine] = Field(..., min_length=1)
    r_low: float = Field(DEFAULT_R_LOW, description="Lower cost ratio: missed delay / intervention")
    r_high: float = Field(DEFAULT_R_HIGH, description="Upper cost ratio: missed delay / intervention")


class DemandRequest(BaseModel):
    categories: Optional[list[str]] = Field(None, description="Default: all categories")
    s: float = Field(3.0, gt=0, description="Cost ratio: one unit short / one unit in excess")


class DemandActuals(BaseModel):
    month: str = Field(..., examples=["2017-10"])
    actuals: dict[str, float] = Field(..., description="Actual demand per category")


class BatchRequest(DelayRequest):
    s: float = Field(3.0, gt=0, description="Cost ratio for the demand stock level")

# ============================================================
# Helpers
# ============================================================
def run(fn, *args, **kwargs):
    """Call the service; invalid inputs (ValueError) become HTTP 422 with a readable message."""
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


def score_orders(req: DelayRequest):
    orders = [o.model_dump(exclude={"record_id"}) for o in req.orders]
    scores = run(service.score_delay, orders, r_low=req.r_low, r_high=req.r_high)
    # echo the inputs in their standard form (service result "input"), followed by the scores
    return [{"record_id": o.record_id, **sc.pop("input"), **sc} for o, sc in zip(req.orders, scores)]


def flatten_delay(row: dict) -> dict:
    """One flat row for the CAP service: top factors as text columns instead of a nested list."""
    flat = {k: v for k, v in row.items() if k != "top_factors"}
    for i in range(3):
        f = row["top_factors"][i] if i < len(row["top_factors"]) else None
        flat[f"top_factor_{i + 1}"] = f"{f['feature']} = {f['value']} ({f['points']:+.1f} pp)" if f else None
    return flat


def flatten_demand(row: dict) -> dict:
    flat = {k: v for k, v in row.items() if k != "contributions"}
    flat["demand_level_contribution"] = row["contributions"].get(
        "Demand level (recent months and same month last year)")
    return flat


def save_table(rows: list[dict], table: str):
    with sqlite3.connect(DB_FILE) as conn:
        pd.DataFrame(rows).to_sql(table, conn, if_exists="replace", index=False)


def read_table(table: str) -> list[dict]:
    if not DB_FILE.exists():
        raise HTTPException(status_code=404, detail="No scored results yet; call /score-batch first")
    with sqlite3.connect(DB_FILE) as conn:
        try:
            df = pd.read_sql(f"SELECT * FROM {table}", conn)
        except Exception:
            raise HTTPException(status_code=404, detail=f"No {table} yet; call /score-batch first")
    if "near_zone_boundary" in df:
        df["near_zone_boundary"] = df["near_zone_boundary"].astype(bool)
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")

# ============================================================
# Endpoints: information
# ============================================================
@app.get("/")
def home():
    return {"message": "Supply Chain Decision Support API", "docs": "/docs",
            "endpoints": ["/health", "/model-info", "/predict/delay", "/predict/demand", "/demand/actuals",
                          "/score-batch", "/scored-results/delay", "/scored-results/demand"]}


@app.get("/health")
def health():
    return {"status": "running"}


@app.get("/model-info")
def model_info():
    return {
        "delay_model": {k: service.delay_meta.get(k) for k in
                        ["model", "created", "training_period", "excluded", "rolling_origin_evaluation"]},
        "demand_model": {k: service.demand_meta.get(k) for k in
                         ["model", "created", "training_period", "rolling_origin_evaluation", "interval_90"]},
        "defaults": {"r_low": DEFAULT_R_LOW, "r_high": DEFAULT_R_HIGH, "s": 3.0},
        "allowed_values": service.allowed_values(),
        "demand_categories": service.categories,
        "next_forecast_month": str(service.next_month),
    }

# ============================================================
# Endpoints: scoring
# ============================================================
@app.post("/predict/delay")
def predict_delay(req: DelayRequest):
    return score_orders(req)


@app.post("/predict/demand")
def predict_demand(req: DemandRequest):
    return run(service.score_demand, req.categories, s=req.s)


@app.post("/demand/actuals")
def add_demand_actuals(req: DemandActuals):
    next_month = run(service.add_demand_actuals, req.month, req.actuals)
    return {"status": "added", "month": req.month, "next_forecast_month": next_month}


@app.post("/score-batch")
def score_batch(req: BatchRequest):
    """Score order lines and all demand categories, and store both for the CAP service."""
    scored_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    delay_rows = [{**flatten_delay(r), "r_low": req.r_low, "r_high": req.r_high, "scored_at": scored_at}
                  for r in score_orders(req)]
    for i, row in enumerate(delay_rows, start=1):
        row["record_id"] = row["record_id"] if row["record_id"] is not None else i
    demand_rows = [{**flatten_demand(r), "scored_at": scored_at}
                   for r in run(service.score_demand, None, s=req.s)]
    save_table(delay_rows, "DelayScores")
    save_table(demand_rows, "DemandScores")
    return {"status": "success", "order_lines_scored": len(delay_rows),
            "demand_categories_scored": len(demand_rows), "scored_at": scored_at}


@app.get("/scored-results/delay")
def scored_delay():
    return read_table("DelayScores")


@app.get("/scored-results/demand")
def scored_demand():
    return read_table("DemandScores")