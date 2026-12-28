## What Olist taught us (compared with DataCo)

In short: our **methodology** carries over to new data, but our **specific model choices** do not.
Part of the DataCo results came from the properties of that dataset, and on real data with changing
conditions a different model turned out better.

### 1. Models
- **Late delivery.** On DataCo, LightGBM was best (AUC 0.767). On Olist, logistic regression ranked better
  (0.732 vs 0.696), while LightGBM was better calibrated. DataCo's delays follow stable, partly simulated
  rules (shipping mode vs promised time), which trees learn easily. On Olist the rule changed (shorter
  promises in 2018-08). Trees cannot predict beyond their training range; a linear model can, if the
  direction is right.
- **Demand.** On DataCo, Random Forest was best (WAPE 6.05%). On Olist, the naive forecast won and Random
  Forest was worst: the series is short and slowed down after a growth phase, so the learned models
  overshot.
- **Common lesson:** the advantage of machine learning depends on the stability and amount of data. The same
  model can be best on one dataset and worst on another (Makridakis et al., 2018; Cerqueira et al., 2022).

### 2. Evaluation methodology
The protocol developed on DataCo revealed the real differences on Olist, and was extended with two elements
that did not arise on DataCo:
- **Label gap:** labels are known only after delivery. Without the gap, LightGBM would have been overstated
  (0.733 instead of 0.696) and would have looked equal to logistic regression.
- **Monthly averaged metrics:** pooling months gives misleading AUC when the late rate varies by month
  (the majority baseline scored 0.335 instead of 0.5).

Time-ordered evaluation was essential: a random split would have hidden the 2018-08 drift.

### 3. Decision layer
- On DataCo (55% late), the p > 1/r rule split orders into meaningful zones. On Olist (7% late), almost all
  orders fall into No Action, and the rule saves money only at high cost ratios (r = 10–20).
- **New insight: ranking and calibration are different properties.** The cost rule relies on calibration,
  which degrades under drift. The ranking is worth more (27–38% savings in hindsight), but this value can be
  realised only if the monthly late level is known.

### 4. Explanations (SHAP)
- On DataCo, SHAP exposed a data artefact (the TRANSFER effect from cancelled shipments). On Olist it found
  a similar issue: LightGBM's top feature, the purchase month, is a **period marker**, not seasonality.
- It also revealed a real effect: promised time is not monotonic on its own, but clearly matters relative to
  distance. And it explained why LightGBM failed in 2018-08.
- **Lesson:** explainability is a tool for validating the model, not only for users. On both datasets it
  found problems that accuracy metrics did not show.

### 5. DataCo itself, in hindsight
DataCo's high accuracy partly reflects its simulated nature (deterministic rules such as Same Day: 0% late
before noon, 95% after). On real data the task is harder (AUC 0.70–0.73) and the monthly level is not
predictable. This does not weaken the DataCo work but puts it in a realistic frame: DataCo was used to build
and test the full system (model, decision, explanation, API, ERP), and Olist showed what remains valid in a
real setting.

### Summary

| | Transfers | Does not transfer |
|---|---|---|
| Methodology | time-ordered evaluation, bootstrap, cost-based decision, SHAP checks | — |
| Model choice | — | LightGBM for delay, Random Forest for demand |
| Decision layer | the logic (p > 1/r) | zone settings (must match the late rate and calibration) |

**In one sentence:** the main value of the research is not a specific model but a **verifiable process**
(time-ordered evaluation with a label gap, cost-based decisions, explanation-based plausibility checks). This
process worked on a second, real dataset and showed when a different model should be chosen.

**Limitation:** Olist is a single marketplace with 20 months of data. Online Retail II, with a longer series,
will test whether machine learning catches up again with enough data, as Cerqueira et al. suggest.