# GulfSignal customer model

## Scope

This model summarizes associations with the Churn label in the repository's 7,043-row sample. There are no verified GCC customers, retention interventions, dated usage sequences or prospectively collected outcomes in this file. Never assign a carrier name, GCC validation result or future time horizon to the scores. The sample resembles [IBM's fictional telecom exercise](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113). The original CSV's provenance and redistribution terms require confirmation before redistributing the raw data. The static export omits the raw file and pickle.

## Method

* Split with stratification and seed 42 into 4,225 training, 1,409 validation and 1,409 test customers. All feature statistics, category dictionaries and K-means centers use training records only. Median imputation handles blank total charges during fitting. The form and CSV require an explicit amount.
* Use three standardized numeric inputs and seven one-hot categorical inputs. The ten fields are identical at training and inference. No customer IDs enter the model. New observations must use the schema in the downloadable example. The input bounds define the demonstration domain.
* The benchmark compares logistic regression, random forest, extremely randomized trees and histogram gradient boosting. Logistic regression was specified as the browser model for transparency and size. See lib/model.json for both validation and test results. A different test split and feature set preclude a direct improvement claim against the original notebook.
* For an input x, each term is the coefficient multiplied by the difference from the training mean. Terms are grouped by field. Adding them to the mean linear predictor gives the log odds. Apply the logistic function to get a score. These interventional linear attributions describe associations. Correlated features can share information.
* The 95% AUC interval resamples held-out rows 300 times with the fitted model fixed. It does not capture training variability. Top-decile precision uses the highest 141 scores with ties resolved by stable input order. The calibration table shows observed proportions per occupied tenth. Thresholds in the UI are descriptive. Do not optimize against the test set.
* Four exploratory K-means groups use the same numeric and categorical representation. Cluster numbers are arbitrary. Differences by senior status, internet service and contract require scrutiny before any operational use. No individual targeting or adverse decisions are justified.

## Retention

For eligible population N, budget B, cost per contact C, assumed incremental retention E in percentage points and contribution per extra retained customer M, contacts equal min(N, floor(B/C)). Incremental contribution equals contacts × E/100 × M. Profit subtracts actual contact spend. Break-even lift is C/M. The simulation assumes a common campaign horizon and constant marginal costs. It is independent of predicted risk. A randomized no-offer group is needed to estimate causal lift.

## Regional forecasts

The annual experiment forecasts the mobile subscription count for each market using the previous year, a three-year trend and Ridge regression. The latter uses three lagged log growth rates with a log growth target. For each target year the training labels start in 2009 and stop before that year. The entire target market is omitted from fitting. The backtest uses eight rolling years and a single revised data vintage. The 2026 estimates are experimental and cannot be interpreted as official totals. A SIM subscription does not necessarily represent a unique person.

## Refresh checks

Run python -m backend.refresh to stage World Bank records outside the published snapshot. Check each indicator's metadata, licence, revisions, missing values and breaks in series. Update the input files only after review. Rebuild with python -m backend.market and compare the new forecasts. Run the tests and inspect changes to the SHA-256 fingerprints. No unattended model promotion or collection of user data occurs.

## Release 2 validation

The tuning study re-estimates imputation, scaling and one-hot levels in each training fold. Validation determines the sigmoid calibration and the logistic operating point. The existing test set was already inspected in earlier research. No claim of independent replication is made. The 20 cross-language parity fixtures use constructed feature combinations.

Batch drift uses a population stability index over ten equally spaced score intervals. Each bin gets a smoothing count of 0.5 on both sides. Below 200 rows the interface suppresses the headline index. The index measures composition and can shift when data entry changes. Checking actual model performance requires labels.

The customer value scenario discounts expected end-of-month contributions at an effective annual rate after applying a constant monthly hazard. Acquisition cost is paid immediately. The Kaplan–Meier tool separately accepts aggregate event and censoring counts, with all subjects entering together. It uses Greenwood normal intervals clipped to the unit interval and suppresses intervals at the endpoints. The included example is synthetic. The original tenure snapshot cannot establish an inception cohort.

Budget allocation uses bounded integer knapsack with binary decomposition and integer cents of expected profit per contact. Outcomes assume constant incremental retention within disjoint audiences. A negative or zero incremental gain receives no budget. Exposure to overlapping offers or unknown causal lift invalidates that interpretation.

The feedback tool normalizes Arabic diacritics and selected letter forms, counts dictionary matches and reverses polarity after a nearby negation. A comment may contain several topics. This transparent baseline does not measure representative satisfaction.
