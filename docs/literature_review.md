# Literature Review Notes

Working notes for the thesis *Explainable and Validated Decision Support for SAP-Based ERP Supply Chain Analytics*.
They summarise how other studies used the DataCo Smart Supply Chain dataset, and which methodological papers support the design choices in this repository.

**My protocol (reference point for all comparisons)**

- **Leakage handling:** Delivery Status, Days for shipping (real), Order Status and the shipping date are excluded, because they are only known after fulfilment. `order_count` is excluded from the demand model.
- **Preprocessing:** categorical features are one-hot encoded, since they are nominal and label encoding would impose an arbitrary order on them. Continuous features are standardised only for the linear models (logistic and Poisson regression), which are sensitive to feature scale. Tree-based models (Random Forest, XGBoost, LightGBM) are invariant to monotonic transformations and are trained on unscaled inputs. All preprocessing runs inside scikit-learn pipelines and is fitted on the training data of each fold only.
- **Validation:** time-based rolling-origin validation, with 6 test months for late delivery and 12 for demand. Items of the same order are never split between training and test.
- **Models:** five model families (logistic regression, RF, XGBoost, LightGBM, CatBoost), tuned with nested time-based validation.
- **Baselines:** a shipping-mode rule for classification; naive, seasonal naive, moving average and ETS for demand.
- **Statistics:** cluster bootstrap confidence intervals, McNemar, Wilcoxon and Holm correction.
- **Results:**
  - late delivery: XGBoost ROC-AUC 0.767 and accuracy 0.717 (time-based). The same model scores 0.896 with a random split.
  - demand: WAPE ≈ 6% for RF, the moving average and Poisson. No model is significantly better than the 3-month moving average.

---

## 1. How other researchers used the DataCo dataset

### 1.1 Late delivery prediction

#### Katangoori (2026), *Supply Chain Analytics*

- **Leakage removal:** drops Delivery Status and Days for shipping (real). I don't use these features either.
- **Feature engineering:** LabelEncoder for categoricals such as Shipping Mode and Order Region. StandardScaler for continuous variables, including for Random Forest and XGBoost.
- **Models:** Random Forest and XGBoost for `Late_delivery_risk`; a Random Forest regressor for Order Profit Per Order.
- **Validation:** random 80/20 split (seed 42) and 5-fold KFold.
- **Baselines:** majority class ("On Time") and logistic regression.

**Compared with my work**

- The random 80/20 split places items of the same order in both training and test data.
- Only Delivery Status and Days for shipping are dropped. Because the shipping date stays in the data, the model can see both dates and calculate "days for shipping" back.
- Label encoding imposes an arbitrary order on nominal categories, and scaling is unnecessary for tree models.
- When I replicate this protocol on my pipeline, I get ROC-AUC 0.93–0.98. The gap to my 0.767 comes from the protocol, not the model.

#### Xue et al. (2026), EAGLE

- **Target:** replaces `Late_delivery_risk` with "actual delivery outcomes". The label is redefined, and it is not clear how the new target was constructed.
- **Model:** hybrid deep learning, with a PatchTST-Lite temporal encoder, an edge-aware graph attention network and a multi-task loss. The supply chain is modelled as a graph.
- **Validation:** one chronological 70/15/15 split.
- **Leakage handling:** removes Delivery Status and actual shipping days.

**Compared with my work**

- It uses a different, node-level target label, so the results are not comparable with mine.

#### Sultana et al. (2025), *JOSCM*

- **Tasks:** regression on actual shipping days; classification on `Late_delivery_risk`.
- **Leakage handling:** the removed columns are not stated.
- **Preprocessing:** label encoding and min-max scaling. It is unclear whether the scaling was fitted on training data only.
- **Validation:** stratified random 80/20 split and 5-fold CV.
- **Models:** default hyperparameters; linear and logistic regression as baselines.

**Compared with my work**

- It uses a random split.
- Actual shipping days used as a regression target is itself post-fulfilment information.

#### Dwivedi, Kadian, Gardiner, Pandey & Lathwal (2025), *Supply Chain Analytics: A Performance Evaluation of Machine Learning, Statistical, and Time-Series Models*

- **Tasks:** sales/demand forecasting, late delivery risk, shipment duration and route mapping.
- **Leakage handling:** none.
- **Preprocessing:** one-hot encoding and StandardScaler.
- **Validation:** split ratio and method not stated; CV is mentioned without a fold count.

**Compared with my work**

- There is no leakage handling: Delivery Status is among the top features.
- The validation is not described.
- The authors themselves acknowledge that the size of the dataset and its limited diversity of products, customers and geography limit the results.

#### Puvvada (2026), *Machine Learning-Based Late Delivery Risk Prediction for Supply Chain Resilience: An Intelligent Warehouse Fulfillment Decision Support Framework* (SSRN)

- **Excluded variables:** Days for shipping (real), Delivery Status, Order Status and the shipping date.
- **Split:** 80/20, grouped by Order Id.
- **Models:** logistic regression, Random Forest and XGBoost, compared with a majority-class baseline.
- **Result:** ROC-AUC 0.7675, accuracy 71.6%.

**Compared with my work**

- It excludes exactly the same variables as I do.
- It keeps items of the same order together, as I do, but its split is random while mine is time-based.
- The results are almost the same as mine (0.767 / 71.7%). This is independent confirmation of the realistic performance level.

#### Li (2026), *When Does Machine Learning Beat Value Sorting? A Three-Dataset Diagnostic of Exposure-Weighted Shipment Prioritization*

- **Target:** delay severity in days, i.e. actual minus scheduled days when positive. Exposure is severity × shipment value.
- **Leakage handling:** actual delivery timestamps, derived labels and other post-shipment fields are excluded. The DataCo feature list is not itemised.
- **Validation:**
  - five outer rolling-origin folds, each test fold following its training data;
  - inner rolling-origin validation;
  - preprocessing fitted on training folds only;
  - the grouping scheme is not specified for DataCo.
- **Model:** XGBoost with 180 trees, max depth 4 and learning rate 0.05.
- **Result:** ranking by late probability captures 10.8% of exposure, compared with 10.0% for random ordering.

**Compared with my work**

- Its validation design is similar to mine: rolling-origin folds, preprocessing fitted on training folds, and paired bootstrap confidence intervals.
- It addresses a different task: prioritising shipments by expected delay exposure under a review budget.
- Consistent with my findings, shipping mode and planned duration are the leading features, and ranking by predicted late probability alone captures barely more exposure than random ordering.

### 1.2 Demand prediction

#### Tran, Nguyen, Nguyen, Pham & Duong (2026), *Explainable LSTM-Based Demand Forecasting for Multi-Channel Retail Supply Chain Performance Analysis*

- **Target:** daily sales, summed across all product categories.
- **Period:** 19 January 2016 – 3 February 2018.
- **Features:** sales lags (1 and 2 days), 3- and 7-day moving averages, day, month and year.
- **Leakage handling:** not explicitly discussed. It is not stated whether the moving averages were shifted to exclude the current day.
- **Split:** chronological 80/20, with no validation set or cross-validation.
- **Models:** XGBoost, Random Forest, Gradient Boosting, Decision Tree, CatBoost, SVM, LightGBM, AdaBoost, MLP and LSTM.

**Compared with my work**

- No naive baseline is evaluated.
- It is not stated whether the moving averages exclude the current day. If they don't, the target leaks into the features.
- The chronological split over January 2016 – February 2018 places the test period largely after September 2017, where the dataset shows a structural break in volume.

#### Shaheryar et al. (2026)

- **Target:** daily sales revenue, summed by date and location.
- **Period:** training from about January 2015 to July 2016; testing from July to December 2016.
- **Features:** sales lags, weather (e.g. maximum temperature), calendar and product features.
- **Validation:** a single 80/20 temporal split without shuffling; walk-forward validation is not used.
- **Tuning:**
  - randomized search with 3-fold CV for XGBoost and CatBoost, without stating whether the folds respected time order;
  - 20 configurations for the tree models, but only three trials for the LSTM.
- **Preprocessing leakage:** StandardScaler is fitted before the chronological split, and forward/backward filling may use later data. The metrics may therefore be optimistic, which the authors acknowledge.

**Compared with my work**

- This is the most careful demand forecasting study on DataCo that I found: it uses a chronological split and an ablation study.
- However:
  - it evaluates a single test period;
  - it reports no naive baseline and no statistical tests;
  - it tunes the tree models and the LSTM with different budgets and validation schemes.
- My rolling-origin evaluation over 12 months adds these elements. It shows that, at the monthly category level, no machine learning model significantly outperforms a 3-month moving average.

---

## 2. Methods and state of the art

### Grinsztajn, Oyallon & Varoquaux (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 35, Datasets and Benchmarks Track.*

- It justifies choosing tree-based ensembles (Random Forest, XGBoost) instead of deep learning for late delivery prediction.
- Tree-based models remain state-of-the-art on tabular data with heterogeneous features. The paper gives three reasons:
  - neural networks learn functions that are too smooth, while sharp decision boundaries are common in tabular data;
  - neural networks are more disrupted by uninformative features;
  - the columns of tabular data have independent meanings, which neural networks exploit poorly.

### Erickson, Purucker, Tschalzev, Holzmüller, Desai, Salinas & Hutter (2025). TabArena: A Living Benchmark for Machine Learning on Tabular Data. *NeurIPS 38, Datasets and Benchmarks Track.*

- It confirms that these model choices are still valid in 2025: gradient-boosted trees remain strong.
- LightGBM and CatBoost are among the best models, which motivates trying them in step 1.4a.
- Deep learning only caught up through extensive tuning time and ensembling. Simpler models are competitive on smaller datasets.
- The validation method influences measured model performance.

### Hollmann, Müller, Purucker, Krishnakumar, Körfer, Hoo, Schirrmeister & Hutter (2025). Accurate predictions on small data with a tabular foundation model. *Nature.*

- TabPFN is a tabular foundation model that outperforms gradient-boosted trees on small datasets of up to 10,000 samples.
- My late delivery data has about 170,000 order lines, which is beyond that range. TabPFN is therefore not applicable here, and gradient boosting remains the choice.

### Makridakis, Spiliotis & Assimakopoulos (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting.*

- In the M5 competition, ML methods (above all LightGBM) clearly outperformed statistical benchmarks.
- But M5 had tens of thousands of daily series with price and event variables.
- With only 17 monthly category-level series and no exogenous information, the DataCo demand data offers far less signal. This helps explain why no ML model outperformed simple benchmarks in my evaluation.

### Ansari et al. (2025). Chronos-2: From Univariate to Universal Forecasting. arXiv:2510.15821.

- Chronos-2 is a pretrained time series foundation model that forecasts zero-shot, without task-specific training. It is included in the demand comparison (step 1.4b).
- This makes it suitable for short series such as the 33 monthly observations per category in DataCo, where models trained from scratch have little data to learn from.
- Note: this is a technical report by the model developers, not peer-reviewed.

### Karaouli, Coquenet, Fromont, Mermillod & Reyboz (2025). How Foundational are Foundation Models for Time Series Forecasting? *NeurIPS 2025 Workshop (BERT²S).*

- Independent evaluation suggests that the zero-shot performance of time series foundation models depends strongly on the domains seen during pretraining.
- On unseen real-world data, these models do not consistently outperform smaller task-specific models, relative to their size and memory cost.
- Chronos-2 is therefore treated as a candidate to be tested against simple statistical baselines, not as an assumed improvement.

### Cerqueira, Torgo & Mozetič (2020). Evaluating time series forecasting models: an empirical study on performance estimation methods. *Machine Learning, 109*(11), 1997–2028.

- It supports the validation decision: time-based and rolling-origin evaluation instead of random K-fold CV.
- Cross-validation can be adequate for stationary series. On real-world, non-stationary data, out-of-sample methods that preserve temporal order give the most accurate estimates.
- DataCo is such a real, non-stationary case.

### Bergmeir, Hyndman & Koo (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis, 120*, 70–83.

- It shows that standard K-fold CV can be valid for purely autoregressive models with uncorrelated errors.
- These conditions don't hold for my data:
  - the monthly demand series have trend, seasonality and a structural break after September 2017;
  - the delay model is a non-autoregressive, order-level classifier in which items of the same order and temporal drift link training and test rows.
- Time-ordered evaluation is therefore used throughout.

### Kapoor & Narayanan (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804.

- Data leakage is a widespread cause of over-optimistic results in ML-based research. The paper's taxonomy, mapped to my work:
  - **L1, no clean separation of training and test data.** Handled by fitting preprocessing inside pipelines, on training folds only.
  - **L2, illegitimate features**, i.e. information not yet known when the forecast is made. This covers Delivery Status, Days for shipping (real), Order Status, the shipping date and `order_count`.
  - **L3, a test set that doesn't reflect real use**, including temporal leakage and dependence between training and test samples. This covers random splits on time-ordered data and items of the same order on both sides.

### Rombouts, Ternes & Wilms (2025). Cross-temporal forecast reconciliation at digital platforms with machine learning. *International Journal of Forecasting, 41*(1), 321–344.

- It supports using WAPE as the main demand metric.
- WAPE is a normalised version of the MAE. It is robust to small or zero values and gives more weight to high-volume series.
- It is a popular metric in operational demand forecasting (delivery platforms).
- Limitation: WAPE assumes a stable mean over time. The paper uses MASE as a robustness check.

---

## 3. References and status

*Peer-reviewed* = published in a journal or main conference after full peer review. *Preprint* = not (yet) peer-reviewed. Always cite the published version; the free copy is only for reading.

| Paper | Venue | Status | Published version | Free copy |
|---|---|---|---|---|
| Grinsztajn et al. (2022) | NeurIPS 35, Datasets & Benchmarks | Peer-reviewed | [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf) | [arXiv:2207.08815](https://arxiv.org/abs/2207.08815) |
| Erickson et al. (2025), TabArena | NeurIPS 38, Datasets & Benchmarks | Peer-reviewed | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) | [arXiv:2506.16791](https://arxiv.org/abs/2506.16791) |
| Hollmann et al. (2025) | *Nature*, 637, 319–326 | Peer-reviewed | [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6) | [PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/) |
| Makridakis et al. (2022) | *Int. J. Forecasting*, 38(4), 1346–1364 | Peer-reviewed | [doi:10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013) | — |
| Cerqueira et al. (2020) | *Machine Learning*, 109(11), 1997–2028 | Peer-reviewed | [doi:10.1007/s10994-020-05910-7](https://doi.org/10.1007/s10994-020-05910-7) | [arXiv:1905.11744](https://arxiv.org/abs/1905.11744) |
| Bergmeir et al. (2018) | *Comput. Stat. & Data Analysis*, 120, 70–83 | Peer-reviewed | [doi:10.1016/j.csda.2017.11.003](https://doi.org/10.1016/j.csda.2017.11.003) | [Monash Bridges](https://bridges.monash.edu/articles/journal_contribution/A_Note_on_the_Validity_of_Cross-Validation_for_Evaluating_Time_Series_Prediction/21521274/1) (2015 working paper) |
| Kapoor & Narayanan (2023) | *Patterns*, 4(9), 100804 | Peer-reviewed | [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | open access |
| Rombouts et al. (2025) | *Int. J. Forecasting*, 41(1), 321–344 | Peer-reviewed | [doi:10.1016/j.ijforecast.2024.05.008](https://doi.org/10.1016/j.ijforecast.2024.05.008) | [arXiv:2402.09033](https://arxiv.org/abs/2402.09033) |
| Karaouli et al. (2025) | NeurIPS 2025 Workshop (BERT²S) | Workshop paper (light review) | [arXiv:2510.00742](https://arxiv.org/abs/2510.00742) | same |
| Ansari et al. (2025), Chronos-2 | Amazon technical report | Preprint | [arXiv:2510.15821](https://arxiv.org/abs/2510.15821) | same |
| Puvvada (2026) | SSRN | Preprint | [doi:10.2139/ssrn.7329238](https://doi.org/10.2139/ssrn.7329238) | same |

Preprints are used only for very recent work (model documentation and 2025–26 DataCo studies). No core methodological claim rests on a preprint alone.
