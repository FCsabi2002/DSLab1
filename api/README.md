# A.3 Supply Chain Decision Support API

The API serves the final models with cost-based decisions and SHAP explanations. It replaces the first system
version's API (1,526 lines) with about 200 lines, because all scoring logic is in `src/service.py` (step A.2);
`api/main.py` only defines the HTTP interface and stores batch results for the CAP service.

**Run locally** (from the repository root): `uvicorn api.main:app --reload`, then open http://127.0.0.1:8000/docs
for the interactive documentation (Swagger).

## Architecture

ERP / SAC → CAP service (OData) → FastAPI (`api/main.py`) → scoring service (`src/service.py`)
→ models, decision rules (`src/decision.py`) and explanations (`src/explain.py`)

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | service status |
| `GET /model-info` | model descriptions and evaluation results, default cost ratios, allowed input values, next forecast month |
| `POST /predict/delay` | score order lines: late risk, three-zone decision, break-even cost ratio, top three factors, explanation |
| `POST /predict/demand` | forecast next month's demand per category: forecast, approximate 90% interval, current level, stock decision, newsvendor stock level, explanation |
| `POST /demand/actuals` | add actual demand for the next month (as an ERP would after month end) |
| `POST /score-batch` | score order lines and all demand categories, and store them in two tables for the CAP service |
| `GET /scored-results/delay`, `GET /scored-results/demand` | stored batch results as flat rows (read by the CAP service) |

## Inputs

- **Order line** (`OrderLine`): only information known when the order is placed. Customer zipcode, order year,
  month, weekday and hour, shipping mode, market, order region, category, department, customer segment and payment
  type, plus an optional `record_id` echoed in the result.
- **Cost ratios** set by the user:
  - `r_low` and `r_high` (default 1.5 and 3): cost of a missed late delivery relative to an intervention (steps 2.1–2.2);
  - `s` (default 3): cost of one unit short relative to one unit in excess (step 2.3).

## Outputs

**Late delivery** (per order line)

| Field | Meaning |
|---|---|
| `delay_risk` | late probability (LightGBM, step 1.5) |
| `delay_decision` | Expedite Shipment / Monitor Closely / No Action, with bounds 1/r_low and 1/r_high (step 2.2) |
| `break_even_cost_ratio` | 1/p: intervening pays off if a missed delay costs more than this many interventions |
| `near_zone_boundary` | true if the probability is within 2 percentage points of a zone bound |
| `top_factors`, `explanation` | the three largest SHAP contributions in percentage points, relative to the model baseline (step 3.2) |

**Demand** (per category, next month)

| Field | Meaning |
|---|---|
| `predicted_demand` | Random Forest forecast (step 1.4b) |
| `interval_low`, `interval_high` | approximate 90% interval with square-root error scaling (step 2.3), clipped at zero |
| `current_level` | mean of the last three months |
| `inventory_decision` | Increase / Maintain / Reduce Stock: only if the whole interval lies above or below the current level |
| `stock_level` | newsvendor stock level for the cost ratio s |
| `contributions`, `explanation` | SHAP contributions in units, with the two demand-level groups combined (steps 3.3–3.4) |

## Changes compared with the first system version

| First version | Problem | New version |
|---|---|---|
| Fixed delay bounds 0.4 / 0.7 | 34% of "No Action" lines were late (step 2.2) | bounds from user-set cost ratios |
| Demand decision compared predicted units with the average price | meaningless comparison | interval-based decision and newsvendor stock level |
| Demand model used `order_count` | target leakage (step 0.3) | lag features computed from the stored monthly history |
| Manual one-hot encoding in about 150 lines | duplicated the pipeline; `"Health and Beauty "` never matched | the model pipeline encodes the raw fields |
| Unknown category values were silently ignored | meaningless predictions | rejected with HTTP 422 and the list of allowed values |
| Delay and demand in one table | each order line repeated the category forecast | two tables: `DelayScores` and `DemandScores` |
| No explanations | – | top factors and explanation text for every prediction |
| About 780 lines of commented-out code; CSV and SQLite storage | hard to maintain | removed; SQLite only |

## Input validation

- Numeric fields are checked by the schema, e.g. `order_hour` 0–23 and `order_month` 1–12.
- Categorical values are matched ignoring case and extra spaces. DataCo contains values such as
  `"South of  USA "` and `"As Seen on  TV!"`, so `"west of usa"` is accepted and mapped to the exact training value.
- Values never seen in training, invalid cost ratios (r_low ≥ r_high) and unknown demand categories return HTTP 422
  with a readable message.

## Local test results

- `/model-info` reports the LightGBM delay model (rolling-origin ROC-AUC 0.767, trained without cancelled shipments)
  and the Random Forest demand model (WAPE 6.05%); the next forecast month is 2017-10.
- The same Same Day order scores 95% (Expedite Shipment, break-even r 1.05) when placed at 15:00 and 6% (No Action,
  break-even r 17.8) at 09:00. The explanation names the order hour and the shipping mode, as in step 3.2.
- Demand forecasts match steps A.1–A.2 (e.g. Cleats 2,258.5 units, interval 2,018–2,457).
- `/score-batch` stored 2 order lines and 17 categories in separate tables.
- Invalid inputs (unknown shipping mode, `order_hour` = 25) returned HTTP 422.

## Limitations

- Demand actuals added through `/demand/actuals` and the stored batch results are kept only while the service runs
  (in memory and a local SQLite file). On SAP BTP Cloud Foundry the file system is not persistent; in a production
  system the ERP would hold the history and the results.
- The demand interval is approximate: its empirical coverage was about 73% in step 2.3.