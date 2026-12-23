# A.4 Automated API tests

`tests/test_api.py` checks all endpoints with the FastAPI `TestClient`, which calls the API like the CAP service
would, without starting a server. The tests use the real deployment artefacts in `models/` and write batch
results to a temporary database, so the real results are never overwritten.

**Run** (from the repository root): `python -m pytest tests -v`

| Area | What is checked |
|---|---|
| Information | the service is running; the LightGBM delay model is loaded; default cost ratios; allowed values without extra spaces |
| Late delivery | all output fields are present and consistent (risk in [0, 1], break-even ratio = 1/p, three top factors, echoed `record_id`) |
| Decision rule | the zone follows the bounds 1/r_low and 1/r_high for three different pairs of cost ratios |
| Model behaviour | the Same Day noon cut-off of step 3.2: the same order is high-risk at 15:00 and low-risk at 09:00 |
| Input matching | values are matched ignoring case and extra spaces |
| Invalid inputs | unknown category value, out-of-range hour, missing field, r_low ≥ r_high, empty request, unknown demand category and s ≤ 0 return HTTP 422 |
| Demand | a forecast for every category; 0 ≤ lower bound ≤ forecast ≤ upper bound; the newsvendor stock level grows with s |
| Batch results | `/score-batch` stores both tables; delay rows are flat (top factors as text columns) for the CAP service |
| Demand actuals | wrong month and missing categories are rejected; correct actuals move the forecast month forward (state is restored afterwards) |

**Result:** all 18 tests pass.

Besides checking the code, the tests protect two results of this work: the cost-based decision rule (step 2.2) and
the model's recognition of the Same Day noon cut-off (step 3.2). If a future retraining or code change broke either
of them, the tests would fail. They should be run after every change to `src/` or `api/` and before deploying to SAP BTP.