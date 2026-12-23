# A.6 Deployment package and batch sender

## Deployment package (`scripts/build_api_package.py`)

The API depends on modules in `src/` and on model files that are not stored on GitHub, so deploying only the
`api/` folder would fail. The build script collects everything the API needs into `build/api/`, the folder
that is pushed to SAP BTP Cloud Foundry (`cf push`):

| Content | Purpose |
|---|---|
| `api/main.py`, `src/` (decision, explain, features, service) | application code; `data.py` and `evaluation.py` are not needed at run time |
| `models/` | LightGBM and Random Forest models, metadata, demand history |
| `requirements.txt` | package versions pinned to the training environment, so that the pickled models load correctly |
| `runtime.txt` | Python version |
| `Procfile` | start command `uvicorn api.main:app` (the first version pointed to a non-existent `app.main`) |
| `manifest.yml` | Cloud Foundry settings: 2 GB memory and disk, Python buildpack, random route |

**Run** (from the repository root): `python scripts/build_api_package.py`. The package was tested locally by
starting the API from `build/api/`. The XGBoost import in `src/explain.py` is now loaded only when an XGBoost model
is explained, so the deployed package does not need XGBoost.

## Batch sender (`scripts/send_batch.py`)

Simulates an ERP system: it takes the order lines of one DataCo month, keeps only the information known when the
order is placed, uses the order item id as `record_id`, and sends them to `POST /score-batch`. The results can then
be read through the CAP service. The same script works locally and on SAP BTP (`--url`).

**Run:** `python scripts/send_batch.py` (defaults: local API, 2017-09, 1,000 lines, r = 1.5 / 3, s = 3);
`--n 0` sends all lines of the month.

**Test result** (1,000 order lines from 2017-09, package started from `build/api/`):

| Zone | Share | Step 2.2 (original XGBoost, test set) |
|---|---|---|
| Expedite Shipment | 39.1% | 37.8% |
| Monitor Closely | 59.2% | 54.9% |
| No Action | 1.7% | 7.3% |

The No Action zone is smaller than in step 2.2. There, it consisted largely of Standard Class lines paid by transfer,
whose low risk came from the labelling artefact found in step 3.5 (cancelled shipments labelled "not late"). The
final model is trained without cancelled shipments, so these lines now fall into the Monitor zone; No Action
contains mainly Same Day orders placed before noon. Invalid months and an unreachable API stop the script with a
readable message.

## Removed files

The old `api/Procfile`, `api/manifest.yml`, `api/requirements.txt` (unpinned, without LightGBM and SHAP) and
`api/scored_results.csv` are replaced by the generated package.