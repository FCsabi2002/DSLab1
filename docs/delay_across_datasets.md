## Late-delivery prediction across three datasets

| | DataCo | Olist | SCMS (RDC lines) |
|---|---|---|---|
| Data | partly simulated e-commerce | real e-commerce marketplace | real international B2B health logistics |
| Best mean AUC | 0.767 (LightGBM) | 0.732 (logistic regression) | 0.545 (LightGBM, not significant) |
| Main signal | shipping mode vs. scheduled time (deterministic rules) | promised time relative to distance | no stable signal |
| Late-rate level over time | stable | monthly 1–19% | quarterly 3–46% |

**What the three datasets show together.**
1. **Predictability depends on what drives lateness.** If it is set by attributes known at order time (DataCo's
   simulated rules, Olist's promise vs. distance), models work. If it is driven by the changing operational
   situation (SCMS), order-level features cannot predict it.
2. **The level over time is the hardest part.** On Olist it limited the value of cost-based decisions; on SCMS it
   dominates completely.
3. **Time-ordered evaluation is essential.** It revealed the policy shift on Olist, the period marker in
   LightGBM, and the time-confounded country effect on SCMS.
4. **Data checks come first.** Two of the three datasets had label artefacts (DataCo: cancelled shipments; SCMS:
   scheduled dates set to delivered dates for two thirds of the lines).
5. **Model choice is secondary to the data.** LightGBM was best on DataCo, logistic regression on Olist, and on
   SCMS neither beat a simple rate.