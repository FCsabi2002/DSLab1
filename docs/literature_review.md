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

### Distance feature (Olist)

The seller–customer distance is the great-circle (haversine) distance between the zip-prefix
coordinates of the customer and the main seller, using a mean Earth radius of 6371 km.
The same feature is used in Olist delivery-delay classification with LightGBM and XGBoost
(Hartman et al., 2026). Limitation: it is a straight-line distance between zip-prefix centroids,
not the road distance.

- Hartman, N., Sarkar, S., & Alhamadani, A. (2026). Learning to predict delivery delays: An analytical
  study of machine learning and oversampling strategies. In *Proceedings of the 2026 9th International
  Conference on Information and Computer Technologies (ICICT 2026)* (pp. 127–135). ACM.
  https://doi.org/10.1145/3803291.3803322

### Simple benchmarks vs. machine learning on short series

On 1,045 monthly M3 series, popular machine learning methods were less accurate than traditional
statistical methods for all horizons (Makridakis et al., 2018). Cerqueira et al. (2022) show that this
holds mainly for small samples: with little data the sample may not represent the underlying process and
learned models fit spurious patterns, while their relative accuracy improves as the sample grows.
This matches our results: Random Forest was the best demand model on DataCo (33 months with a yearly lag),
but the naive forecast won on Olist (20 months, 154–224 training rows, growth followed by a slowdown).

- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and machine learning forecasting
  methods: Concerns and ways forward. *PLOS ONE*, 13(3), e0194889. https://doi.org/10.1371/journal.pone.0194889
- Cerqueira, V., Torgo, L., & Soares, C. (2022). [Title from the DOI page]. *[Journal]*, [volume], [pages].
  https://doi.org/10.1007/s10844-022-00713-9
---

## 3. Decision thresholds (Phase 2)

In Phase 2, five threshold rules are compared for turning the late delivery probability into an intervention decision. The table below gives the source behind each rule.

| Rule | Source | What it supports |
|---|---|---|
| Default 0.5 threshold | scikit-learn documentation; Esposito et al. (2021) | 0.5 is a hard-coded software default and rarely optimal |
| Theoretical threshold 1/r | Elkan (2001); Vanderschueren et al. (2022); Van Calster et al. (2019) | cost-optimal threshold for calibrated probabilities; predict-then-optimize framing; dependence on calibration |
| Cost-tuned threshold | scikit-learn `TunedThresholdClassifierCV`; Esposito et al. (2021); Vanderschueren et al. (2022) | choosing the threshold that minimises business cost on validation data |
| Youden / F1 (v2 method) | Youden (1950); Lipton et al. (2014) | the original definitions of the methods used in the first system version |
| Shipping-mode rule | own data analysis; Li (2026); Kapoor & Narayanan (2023) | no literature needed: a data-derived baseline without ML |

### scikit-learn documentation (version 1.5 and later). Tuning the decision threshold for class prediction.

- For binary classification, scikit-learn predicts the positive class when the predicted probability exceeds 0.5. The documentation states that such hard-coded rules are not ideal for most use cases.
- It splits classification into a statistical problem (estimating probabilities) and a decision problem (acting on them). This is the conceptual frame of Phase 2.
- `TunedThresholdClassifierCV` selects the threshold with internal cross-validation; the official example minimises a business cost. My cost-tuned threshold does the same with time-ordered validation.

### Esposito, Landrum, Schneider, Stiefl & Riniker (2021). GHOST: Adjusting the Decision Threshold to Handle Imbalanced Data in Machine Learning. *Journal of Chemical Information and Modeling, 61*(6), 2623–2640.

- The default threshold of 0.5 is often not ideal, and adjusting the decision threshold is an effective strategy.
- Across several classifiers, most benefit from threshold optimisation.
- Thresholding is described as a cost-sensitive approach that searches for the optimal decision threshold.

### Elkan (2001). The Foundations of Cost-Sensitive Learning. *IJCAI 2001.*

- The original derivation of the cost-optimal threshold: with well-calibrated probabilities, the optimal decision is to act when p > C_FP / (C_FP + C_FN). With an intervention cost of 1 and a missed-delay cost of r, this becomes p > 1/r.
- Older than 10 years, but it is the foundational result and is still cited by current work (including the scikit-learn documentation).

### Vanderschueren, Verdonck, Baesens & Verbeke (2022). Predict-then-optimize or predict-and-optimize? An empirical evaluation of cost-sensitive learning strategies. *Information Sciences, 594*, 400–415.

- Frames the approach as predict-then-optimize: first a predictive model is built, then it is used to optimise decisions.
- Separates cost-sensitive model training from cost-sensitive decision-making. Phase 2 belongs to the second category: the model stays the same, only the decision rule changes.
- Recent, peer-reviewed main source for the cost-based thresholds.

### Van Calster, McLernon, van Smeden, Wynants & Steyerberg (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine, 17*, 230.

- Risk estimates can be unreliable even when discrimination (AUC) is good, for example systematically too high.
- Poorly calibrated models can mislead decisions. This is why the theoretical 1/r threshold requires a calibration check, and why the cost-tuned threshold is included as a calibration-independent alternative.

### Youden (1950). Index for rating diagnostic tests. *Cancer, 3*(1), 32–35.

- Original definition of the Youden index (sensitivity + specificity − 1), used in the first system version to select the threshold.
- Classic exception to the 10-year rule.

### Lipton, Elkan & Narayanaswamy (2014). Optimal thresholding of classifiers to maximize F1 measure. *ECML PKDD 2014.*

- The reference for the F1-optimal threshold used in the first system version.
- Note: the F1 score ignores true negatives, so it does not reflect intervention costs.

### Shipping-mode rule: no external source

- This is my own data-derived baseline. In DataCo, the scheduled shipping time is fully determined by the shipping mode (First 1 day, Same Day 0, Second 2, Standard 4). In step 0.6, this rule alone reached ROC-AUC 0.724.
- Li (2026) also finds shipping mode and planned duration to be the leading features on DataCo.
- Kapoor & Narayanan (2023) show that complex models often lose their advantage once leakage is removed. The added value of ML must therefore always be measured against a simple non-ML rule.

### Demand decisions: newsvendor stock level (Phase 2.3)

The recommended stock level uses the newsvendor model. With s = cost of one unit short / cost of one unit in excess, the cost-optimal stock is the critical quantile s/(1+s) of the demand distribution. The quantile is taken from the empirical distribution of past forecast errors of the Random Forest.

#### Huber, Müller, Fleischmann & Stuckenschmidt (2019). A data-driven newsvendor problem: From data to decision. *European Journal of Operational Research, 278*(3), 904–915.

- **Main source.** The newsvendor model captures the trade-off between overstocking costs and unsatisfied customers.
- The classical solution assumes a known demand distribution, which is rarely available in practice. Data allow the use of empirical distributions instead, which is exactly my approach (empirical forecast errors, no normality assumption).
- Finding: ML approaches clearly outperform traditional methods on sufficiently large data, and the benefit of better forecasting dominates the other benefits of data-driven methods. Useful for the Discussion: forecast quality drives stock decision quality.

#### Ban & Rudin (2019). The Big Data Newsvendor: Practical Insights from Machine Learning. *Operations Research, 67*(1), 90–108.

- Distinguishes the two-step approach (estimate the demand distribution, then optimise the order quantity) from single-step ML algorithms that learn the order quantity directly (equivalent to quantile regression).
- My method is the two-step variant: Random Forest forecast + empirical error quantile. A single-step quantile model is a future-work option.

#### Qin, Wang, Vakharia, Chen & Seref (2011). The newsvendor problem: Review and directions for future research. *European Journal of Operational Research, 213*(2), 361–374.

- Review of the newsvendor problem, one of the classical problems of inventory management. Used only to define the model.
- Older than 10 years (classic review); the methodological argument rests on Huber et al. (2019) and Ban & Rudin (2019).

---

## 4. Explainability (Phase 3)

The first system version only plotted the models' built-in impurity-based `feature_importances_`. Phase 3 replaces this with SHAP explanations, at the global level (which features matter overall) and the local level (why one order got its risk score).

### Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 4765–4774.

- Introduces SHAP (SHapley Additive exPlanations), which assigns each feature an importance value for a particular prediction.
- Identifies a class of additive feature attribution measures and shows that one unique solution in this class has a set of desirable properties. The class unifies six earlier methods.
- Additivity matters for my work: the SHAP values of the one-hot columns of a variable can be summed to get the contribution of the original variable (e.g. all `Shipping Mode_*` columns → "Shipping Mode").

### Lundberg, Erion, Chen, DeGrave, Prutkin, Nair, Katz, Himmelfarb, Bansal & Lee (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67.

- TreeExplainer: a polynomial-time algorithm that computes exact game-theoretic (SHAP) explanations for tree ensembles such as random forests and gradient boosted trees.
- Combining many local explanations represents global model structure while staying faithful to the model for each prediction. This is the basis of steps 3.1 (global) and 3.2 (local).
- Parts of TreeExplainer are included in XGBoost and LightGBM, so XGBoost's built-in SHAP contributions (`pred_contribs=True`) compute the same exact values.

### scikit-learn documentation. Permutation Importance vs Random Forest Feature Importance (MDI).

- Impurity-based importances are biased towards high-cardinality features and are computed on training-set statistics, so they can be high even for features that do not help predictions generalise.
- Explains why the `feature_importances_` plot of the first system version is not a reliable explanation. Permutation importance on held-out data is used as an independent check of the SHAP ranking.

---

## 5. References and status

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
| scikit-learn docs, threshold tuning | Software documentation | Documentation | [scikit-learn.org](https://scikit-learn.org/stable/modules/classification_threshold.html) | same |
| Esposito et al. (2021), GHOST | *J. Chem. Inf. Model.*, 61(6), 2623–2640 | Peer-reviewed | [doi:10.1021/acs.jcim.1c00160](https://doi.org/10.1021/acs.jcim.1c00160) | — |
| Elkan (2001) | IJCAI 2001 | Peer-reviewed (older than 10 years, foundational) | IJCAI proceedings | — |
| Vanderschueren et al. (2022) | *Information Sciences*, 594, 400–415 | Peer-reviewed | [doi:10.1016/j.ins.2022.02.021](https://doi.org/10.1016/j.ins.2022.02.021) | [Southampton ePrints](https://eprints.soton.ac.uk/475356/) |
| Van Calster et al. (2019) | *BMC Medicine*, 17, 230 | Peer-reviewed | [doi:10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7) | open access |
| Youden (1950) | *Cancer*, 3(1), 32–35 | Peer-reviewed (classic) | to verify | — |
| Lipton et al. (2014) | ECML PKDD 2014 | Peer-reviewed (older than 10 years) | to verify | — |
| Huber et al. (2019) | *Eur. J. Oper. Res.*, 278(3), 904–915 | Peer-reviewed | [doi:10.1016/j.ejor.2019.04.043](https://doi.org/10.1016/j.ejor.2019.04.043) | [SSRN](https://ssrn.com/abstract=3090901) |
| Ban & Rudin (2019) | *Operations Research*, 67(1), 90–108 | Peer-reviewed | [doi:10.1287/opre.2018.1757](https://doi.org/10.1287/opre.2018.1757) | [LBS Research Online](http://lbsresearch.london.edu/966/) |
| Qin et al. (2011) | *Eur. J. Oper. Res.*, 213(2), 361–374 | Peer-reviewed (older than 10 years, classic review) | [doi:10.1016/j.ejor.2010.11.024](https://doi.org/10.1016/j.ejor.2010.11.024) | [URI DigitalCommons](https://digitalcommons.uri.edu/cba_facpubs/32) |
| Lundberg & Lee (2017), SHAP | NIPS 30, 4765–4774 | Peer-reviewed | [NeurIPS proceedings](https://papers.nips.cc/paper/7062-a) | [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) |
| Lundberg et al. (2020), TreeExplainer | *Nature Machine Intelligence*, 2(1), 56–67 | Peer-reviewed | [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9) | [PMC7326367](https://pmc.ncbi.nlm.nih.gov/articles/PMC7326367) |
| scikit-learn docs, permutation vs MDI importance | Software documentation | Documentation | [scikit-learn.org](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html) | same |
| Hartman et al. (2026) | Olist delay classification, haversine distance feature | used, distance feature |
| Makridakis et al. (2018) | ML vs statistical forecasting on M3 | used, O.5 interpretation |
| Cerqueira et al. (2022) | sample size decides ML vs statistical | used, O.5 interpretation |

Preprints are used only for very recent work (model documentation and 2025–26 DataCo studies). No core methodological claim rests on a preprint alone.
