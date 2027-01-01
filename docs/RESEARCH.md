# GulfSignal 3.0 research and reproducibility

## Population and intended use

Use the [model arena](https://gulfsignal.vercel.app/#frontier) to explore ranking quality and error costs. The 7,043-row sample has 6,947 distinct profiles over the ten selected inputs. Its churn target has no reliable Gulf carrier attribution or subscriber-level timeline. The [deployed logistic scorer](MODEL.md) retains its original parameters and separate 60/20/20 holdout protocol. The arena is a retrospective comparison. Using it for model selection consumes its value as an independent test.

## Reproduce the experiment

Run in a Python 3.14 environment from the repository root.

~~~sh
python -m pip install -r requirements-research.txt
python -m backend.frontier
python -m backend.explain
python -m pytest tests -q
npm ci
npm run build
npm test
~~~

The experiment writes lib/frontier.json. It exports aggregate score histograms, metrics, model settings, package versions and segment summaries. Individual customer IDs and predictions are excluded. Training uses CPU. Library versions, platform and numerical precision can affect the last digits.

## Validation

Five stratified group folds hold out every profile exactly once. Hashing the ten raw feature values after numeric conversion keeps duplicates together. Every training fold fits its own numeric medians, scaling and categorical encoder. CatBoost uses the raw categorical fields. No model includes a customer identifier.

Three inner group folds produce training predictions for logistic stacking over logistic regression and XGBoost. A separate histogram booster uses nine Optuna trials per outer fold with average precision as the objective. Two logistic ablations remove the billing fields or the contract term. The other estimators use fixed settings.

The table pools held-out predictions. Threshold controls use integer percent boundaries on the 100 score bins. Relative error cost is false alarms plus the chosen multiplier times missed churners. Score calibration plots use ten bins. Bootstrap intervals resample entire feature profiles 300 times with paired models and fixed predictions. These intervals do not capture retraining variability or account for multiple comparisons.

| Model | ROC AUC | Average precision |
| --- | ---: | ---: |
| Logistic regression | 0.8412 | 0.6395 |
| XGBoost | 0.8466 | 0.6603 |
| LightGBM | 0.8447 | 0.6603 |
| CatBoost | 0.8458 | 0.6595 |
| Tuned histogram | 0.8464 | 0.6574 |
| Stacked model | 0.8466 | 0.6608 |
| Logistic without billing | 0.8389 | 0.6319 |
| Logistic without contract | 0.8346 | 0.6344 |

The stack improved average precision by about 0.021 over logistic regression. Its small lead over other boosted approaches is insufficient to claim a reliable winner. A contract term helps discriminate on this sample. An intervention changing the contract could have a different effect.

## Deployed model audit

The separate explanation export checks the training means and test AUC against the shipped logistic coefficients. For a linear logit, multiplying each coefficient by its input minus the training mean gives exact interventional SHAP values on the log-odds scale. Sum one-hot columns by original field before averaging absolute values. Thirty joint permutations keep internet-service combinations intact. Partial dependence for numeric inputs uses sample percentile values. The FPR and FNR tables are descriptive and do not establish fairness or causality.

## Exploration and uncertainty

- Segmentation uses all feature rows without labels. PCA projects centroids for display. Silhouette uses up to 1,500 sampled non-noise rows. DBSCAN can label many records as noise, making comparisons sensitive to the included population. Groups smaller than 15 are suppressed. Cluster IDs are specific to this exploratory fit.
- The lifecycle simulator draws 2,000 pairs of monthly churn and treatment-effect assumptions. For each parameter, the shock equals the chosen scale times a sum of three independent Uniform(−0.5, 0.5) draws. Probabilities are clipped to [0,1]. Profit compares expected retained margins with and without the intervention, discounted at 8% per year, less upfront contact spend. The 5th and 95th percentiles express scenario variability under these assumptions.
- The uplift exercise generates 12,000 simulated customers with independent risk and responsiveness, random assignment at probability 0.5 and a binary retention outcome. Half the rows estimate six response group effects. The rest estimate cumulative incremental saves with inverse probability weighting. Qini integrates the difference from uniform targeting on a grid spaced by 10 percentage points. The demonstration deliberately includes treatment heterogeneity.
- Mobile forecasts use only consecutive observations ending at the selected year. The alternatives are persistence, a trailing three-year slope and damped Holt smoothing with level 0.6, trend 0.3 and damping 0.85. Evaluate one-step MAE separately from multi-year extrapolations.
- The batch monitor uses ten smoothed probability bins. PSI uses natural logarithms and Jensen-Shannon divergence uses bits. Score drift cannot establish performance degradation without labels.

## Privacy and deployment

Market queries use local rules for metric names, countries and years. The briefing watchlist, pinned public indicators, theme, language and recent workspace names use local storage. Profile imports stay in memory. Import only trusted de-identified files. Header warnings are heuristic. The service worker caches a fixed list of application assets. Live tariff checks and analytics require network access. Use the browser's site data controls to clear saved preferences and offline assets.
