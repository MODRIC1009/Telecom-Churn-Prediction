# GulfSignal | results at a glance

## Real customer benchmark outside the GCC

The [UCI Iranian Churn study](https://doi.org/10.24432/C5JW3Z) includes 495 churn events among 3,150 subscribers. Every row received a score from a model trained without its feature profile. The table pools all five held-out folds. Counts use an illustrative 50% alert threshold.

| Model | ROC AUC | Average precision | Brier | Correct alerts | False alarms | Missed events |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.925 | 0.750 | 0.0718 | 213 | 34 | 282 |
| Gradient boosting | 0.977 | 0.907 | 0.0411 | 384 | 81 | 111 |

At this threshold boosting caught 171 additional churn events and raised 47 additional false alarms. The training-prevalence baseline had Brier score 0.1325. These results cannot establish performance in GCC markets. The data, label timing and validation differ from the 7,043-row sample.

## Ooredoo mobile churn disclosures

The 2025 rolling comparison uses 12 market and release pairs in Qatar, Kuwait and Oman. Previous-report persistence had the smallest mean absolute error at 0.333 percentage points. Pooled Ridge scored 0.505 and the same period last year scored 0.583. For this sample, use the previous disclosure as the benchmark to beat. The series is small and rounded, with overlapping reporting windows. These results describe aggregate reports only. See the [source-linked observations](https://modric1009.github.io/Telecom-Churn-Prediction/#compare) and [method](MODEL.md#aggregate-disclosure-experiment).

The [Q1 2026 commercial KPI slide](https://www.ooredoo.com/wp-content/uploads/2026/05/ORDS_Presentation-Q1-2026.pdf#page=30) reports 5% mobile churn in Qatar, 2% in Kuwait and 2% in Oman. Applying the previously published model through FY 2025 gave estimates of 5.89%, 2.18% and 3.11%. Across these three observations, the same quarter last year had the lowest error at 0.333 percentage points. Previous-report persistence scored 0.667 and Ridge scored 0.725. This is a retrospective test on a later report and is too small to choose a production model.

## Annual mobile subscription backtests

Mean absolute error in subscriptions across eight one-year predictions, 2018 to 2025. Each transfer model excluded the target country from fitting. Smaller errors are better.

| ISO | Last year | Linear trend | Cross-market Ridge | Lowest MAE |
|---|---:|---:|---:|---|
| ARE | 1,017,814 | 948,417 | 811,658 | transfer |
| SAU | 1,966,831 | 2,547,782 | 1,141,805 | transfer |
| BHR | 168,397 | 223,441 | 167,344 | transfer |
| KWT | 290,280 | 397,475 | 334,082 | previous |
| OMN | 271,816 | 295,404 | 406,862 | previous |
| QAT | 148,449 | 289,784 | 271,564 | previous |

## Customer benchmark

Stratified test set of 1,409 customers. These scores belong to the original non-GCC sample. Precision in the top tenth refers to the highest 141 scores. Recall uses a 0.50 threshold.

| Model | ROC AUC | Average precision | Recall | Top tenth precision | Brier score |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.840 | 0.627 | 54.8% | 73.0% | 0.139 |
| Random forest | 0.838 | 0.641 | 49.5% | 75.9% | 0.138 |
| Extra trees | 0.832 | 0.634 | 51.3% | 75.2% | 0.141 |
| Histogram boosting | 0.842 | 0.656 | 50.0% | 77.3% | 0.136 |

The browser uses logistic regression for its compact representation and exact additive explanation. Histogram boosting had stronger ranking performance in this test. Independent temporal data would be needed to support real deployment.

[Method and limitations](MODEL.md)
## Boosting and decision cost study

Four-fold stratified training cross-validation compared 12 settings by average precision. The top mean was 0.6613, with a fold standard deviation of 0.0116. Five leaf nodes, 120 iterations and L2 of 5 were selected. The held-out ROC AUC was 0.8448 and average precision was 0.6610. Validation-fitted sigmoid calibration changed the test Brier score from 0.13569388 to 0.13569305. This negligible change is insufficient evidence of materially better calibration. The transparent browser model remains logistic regression.

For that logistic model, illustrative costs of three units per missed churner and one per false alarm led to a validation threshold of 0.35. On the 1,409 test records this caught 271 of 374 churners and produced 221 false alarms. At the original 0.50 threshold, the same model found 205 with 118 false alarms. Both the cost ratio and test reuse matter. None of these results establishes operator-level performance in the Gulf.
