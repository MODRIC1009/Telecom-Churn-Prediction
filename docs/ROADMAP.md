# GulfSignal 4.0 · release and evidence guide

[Launch](https://gulfsignal.vercel.app/) · [Model methods](RESEARCH.md) · [Validation runs](https://github.com/MODRIC1009/Telecom-Churn-Prediction/actions)

## Working with the release

| Workspace | Capability | Evidence or limit |
| --- | --- | --- |
| [Home](https://gulfsignal.vercel.app/#overview) | Guided journey, frosted controls, night and presentation modes, keyboard search and recent views | Ctrl+K searches pages, brands and tariffs. High contrast is in the search dialog. |
| [Atlas](https://gulfsignal.vercel.app/#atlas) | WebGL 2 ray-sphere rendering, national 2G–5G layers, linked time matrix, ranking, radar, parallel coordinates, composition and scatter | The globe falls back to Canvas. The 2D projection is always selectable. Generalized boundaries and pins are illustrative. National reach does not locate towers. |
| [Forecasts](https://gulfsignal.vercel.app/#forecast) | Seven benchmarks, horizon-specific backtesting, bottom-up regional totals, error bands and stress controls | 26 annual observations per market. No inferred monthly seasonality. |
| [Predictor](https://gulfsignal.vercel.app/#predict) | Attribution, uncertainty, contract sensitivity and review flags | The sample lacks GCC validation. A low distance cannot prove model suitability. |
| [Model arena](https://gulfsignal.vercel.app/#frontier) | Profile-grouped nested study, feature ablation, bootstrap comparisons, calibration, gains, distributions, subgroup audit, learning curves, EBM interactions and resource measurements | Grouped and fixed-split results have different protocols. |
| [Segmentation](https://gulfsignal.vercel.app/#segments) | PCA and UMAP projections, mixture, density, centroid and hierarchical algorithms, stability checks | Only aggregate centroids are exported. Cluster identities do not transfer to the deployed predictor. |
| [Retention](https://gulfsignal.vercel.app/#retention) | Integer allocation, capacity and frequency limits, downside scenarios, Pareto selection and simulated renewal journey | All financial effects are hypotheses. The two-audience grid uses increments of 100. |
| [Simulation](https://gulfsignal.vercel.app/#twin) | Monte Carlo margin paths, undo/redo, shareable assumptions, randomized retail uplift benchmark | URL fragments contain seven numerical assumptions only. Retail email response is a separate educational experiment. |
| [Dataset studio](https://gulfsignal.vercel.app/#profile) | CSV and XLSX import, mapping, quality and correlation checks, screening, local reports and monthly outcome monitoring | No server-side customer storage. Monthly aggregation requires an outcome and YYYY-MM field. Use de-identified inputs. |
| [Briefing](https://gulfsignal.vercel.app/#desk) | Follow-up queries, named layouts, watchlists, resizable indicators, executive reports and PowerPoint | Browser AI drafts English summaries only when a compatible model is already installed. Computed answers are available independently. |
| [Trust](https://gulfsignal.vercel.app/#trust) | Release fingerprints, data completeness, architecture, source status and workflow links | The production scorer remains logistic. No automatic model promotion. |

## Reproduction

Use the versions in requirements-research.txt. From a clean checkout run the commands below after the core model and experiment exports exist. The checked-in exports support normal builds without research packages.

~~~sh
python -m backend.horizon
python -m backend.uplift --download
python -m backend.reliability
python -m backend.registry
~~~

Review the printed fingerprints and validation results after retraining. Run `python -m backend.registry --write` to record an accepted bundle and `python -m backend.registry --verify` to check it. The default command only prints the proposed manifest.

The retail download is the [scikit-uplift release](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1) of Kevin Hillstrom's 2008 MineThatData experiment. Only the pre-treatment columns are features. We condition on the men's email and no-email arms and leave out the women's email arm. Within this comparison assignment probability is 0.5. The split reserves 17,046 shoppers for evaluation. A 180-tree forest learns partitions from the transformed outcome in one half of each training permutation and estimates leaf differences in the other half. A separate random forest ranks expected outcomes without estimating incremental impact. For each prefix, cumulative gain is the sum of inverse-assignment-weighted events divided by the entire evaluation count. AUUC integrates this curve. Qini subtracts the area under uniform targeting. The unadjusted difference in proportions has a large-sample 95% interval. These intervals do not cover ranking gains, model selection or multiple comparisons. The raw trial is ignored by git.

Forecasts use expanding origins starting with 2000–2011. Each horizon has 14 to 10 retrospective tests. ARIMA and local-level state-space fits fall back to persistence on convergence failure. Other options are a linear Bayesian ridge, damped Holt, gradient boosting on the three most recent scaled differences and a median ensemble. Regional points sum country forecasts at each origin. For n absolute errors the band radius is the ordered error at rank ceil(0.8 × (n + 1)). The lower bound is clipped to zero. These are historical ranges with dependent errors, not coverage guarantees. Stress is a percentage change in the point estimate.

The deployed score is unchanged. The review rule uses squared distance from the nearest fitted cluster centre above the training 99th percentile. Coefficient covariance from 80 resampled logistic refits approximates a 95% logit range, with preprocessing held fixed. The learning curve uses the same fixed preprocessing fitted on the full training partition. The adversarial audit predicts split membership using features only. The EBM uses six pair terms. Inference timing averages ten CPU passes on the 1,409 test rows. Serialized size measures the fitted estimator only. Ten resampled K-means fits supply an adjusted Rand comparison on test data. UMAP trustworthiness uses a seeded 1,000-row sample. HDBSCAN operates in feature space before visualization.

## Recovery and checks

CI verifies the committed artifact hashes with `python -m backend.registry --verify`. Research runs can change timings and hashes. Review differences before intentionally refreshing lib/registry.json. Use `python -m backend.registry --stage COMMIT` with a previously validated ancestor from this release onward to reconstruct and validate a snapshot under .tmp/rollback. The command leaves the active model untouched. For production recovery, restore the matching model bundle, release manifest and scoring code together, run the full checks and publish a new commit on main. Vercel retains the previous successful deployment if a new build fails.

Alternative implementations keep this a free public project. The site uses local rules and optional installed browser inference, aggregate national coverage instead of fabricated signal grids, Git-based release history and human-reviewed recovery. No paid API is required. Proper names, some technical output and provider source text retain their original language.
