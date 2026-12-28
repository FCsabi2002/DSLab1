## Demand forecasting across three datasets

| | DataCo | Olist | Online Retail II |
|---|---|---|---|
| Unit | category (17) | category (14) | product (115) |
| History | 33 months | 20 months | 24 months / 103 weeks |
| Training rows (first fold) | several hundred | 154 | 690 monthly / ~4,000 weekly |
| Pattern | stable, partly simulated | growth, one-off peak, slowdown | yearly season, mature products declining |
| Best method | Random Forest (WAPE 6.05%) | Naive (12.4%) | monthly: moving average ≈ ML (≈36%); weekly: Poisson (54.1%) |

**What the three datasets show together.**
1. **No single best model.** The winner depends on the length, stability and aggregation level of the series.
2. **Simple benchmarks are essential.** On Olist the naive forecast won; on Online Retail II monthly, a moving
   average matched the learned models. Without these benchmarks the machine learning results would have been
   overstated (Makridakis et al., 2018).
3. **More data favours machine learning.** Across datasets and, more cleanly, within Online Retail II
   (monthly vs weekly), learned models gain ground as the number of training points grows (Cerqueira et al., 2022).
4. **Seasonal lags can mislead.** A yearly lag helps only if the level is stable. On declining products,
   last year's value overshoots by a third.
5. **Poisson regression is a robust learned choice** on Olist and Online Retail II: it models ratios to each
   series' own level and handles growth or decline better than Random Forest.

**Implication for the system.** The demand pipeline (model, intervals, stock decision) should be built with
the model choice as a parameter, selected per dataset by rolling-origin evaluation against naive, seasonal
naive and moving-average benchmarks. The DataCo Random Forest is the right choice for DataCo, not a universal one.