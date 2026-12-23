# A.5 CAP prediction service

The CAP service exposes the API's batch results as OData V4 for SAP Analytics Cloud, at
`/odata/v4/prediction/` with two read-only entities:

| Entity | Grain | Key | Source |
|---|---|---|---|
| `DelayScores` | one order line | `record_id` | `GET /scored-results/delay` |
| `DemandScores` | one category and forecast month | `category_name`, `forecast_month` | `GET /scored-results/demand` |

**Run locally** (Node.js ≥ 22.12): in `cap/`, `npm install`, then `npm start` (http://localhost:4004).
The API must be running; its address is set with `FASTAPI_BASE_URL` (default `http://127.0.0.1:8000`).

## Structure

- `db/schema.cds`: data model (namespace `scm`) with the two tables
- `srv/prediction-service.cds`: the OData service, read-only projections on the tables
- `srv/prediction-service.js`: before each read, refreshes the tables from the API
- `package.json`: CAP 10 with an in-memory SQLite database

## How a request is answered

Before each READ, the service refreshes an in-memory table from the API, at most every `REFRESH_SECONDS`
(default 30). The table content is replaced in one transaction, so a request never sees a half-filled table.
CAP's generic handler then answers the request from the table. As a result, all OData query options used by
SAP Analytics Cloud work without custom code: `$filter`, `$select`, `$orderby`, `$top`, `$skip` and `$count`.
If the API returns 404 (nothing scored yet), the entity is empty; if the API is unreachable, the service returns
HTTP 502 with a readable message.

## Changes compared with the first system version

| First version | Problem | New version |
|---|---|---|
| One entity (`ScoredResults`) for delay and demand | each order line repeated the category forecast | two entities with their own grain and keys |
| Rows returned directly from the custom handler | `$filter`, `$top`, `$select` were ignored and `$count` returned 0 | in-memory table, answered by CAP's generic handler |
| Fields mapped one by one in JavaScript | every model change needed a code change | fields taken from the CDS model |
| `.cds` and `.js` files without a project | could not be run locally | complete CAP project (`package.json`, `db/`, `srv/`) |
| Text values stored as entered | the same region could appear under several spellings | the API returns standardised values (e.g. "west of usa" → "West of USA") |
| Decimal values serialised as text | – | numeric values as `Double` |

**New fields:**
- `DelayScores`: break-even cost ratio, zone-boundary flag, top three factors, explanation, and the cost ratios used;
- `DemandScores`: interval bounds, current level, newsvendor stock level and its cost ratio, demand-level
  contribution, and explanation.

## Local test results

With the API and the CAP service running together, after `/score-batch`:

- `DelayScores` returned both order lines with all fields and standardised text values;
- `DelayScores/$count` returned 2;
- `DemandScores?$orderby=predicted_demand desc&$top=3` returned Cleats (2,258.5), Women's Apparel (1,982.4)
  and Indoor/Outdoor Games (1,827.1);
- `$filter=delay_decision eq 'Expedite Shipment'` with `$select` returned only the matching line and fields.

## Open point for SAP BTP

Locally the service runs in the development profile without authentication. In the production profile on SAP BTP,
CAP requires authentication by default. How SAP Analytics Cloud authenticates against the service is decided in
Phase 4.