# GulfSignal customer model

See the [10.0 research report](V10.md#research-report-and-data-cards) for paired comparisons and negative results. The reference classifier remains in use.

## Independent public subscriber study

Source and attribution — [Iranian Churn, UCI Machine Learning Repository (2020)](https://doi.org/10.24432/C5JW3Z) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). GulfSignal derives aggregate metrics from the original records. The publisher describes nine months of features and churn status at the end of month twelve. This is a separate dataset, model and evaluation population. It does not feed the GCC disclosure experiment or interactive sample predictor.

Run python -m backend.public_benchmark --download after installing requirements.txt. The command checks the exact CSV size and SHA-256, caches the source archive in ignored .tmp and produces lib/public-benchmark.json. Run again without --download to reuse the archive. Only aggregate metrics and provenance appear in the browser.

The nine inputs describe calls, complaints, tenure, charges, usage, SMS, distinct numbers and plan type. Status and engineered customer value are withheld to reduce proxy leakage. Both age fields are excluded. Identical input vectors stay together in five stratified group folds, using seed 42. This limits duplicate leakage but cannot identify the same person with changing records. Calendar-based splits and actual person identifiers are unavailable.

Logistic regression uses training-only standardization. Histogram gradient boosting uses 100 iterations, a maximum of 15 leaves, a minimum leaf size of 20 and L2 penalty 1. No early stopping or threshold tuning occurs. The study reports pooled out-of-fold predictions, not an external test of deployment readiness. Threshold controls recompute alert counts from 19 aggregate cutoffs per model. Positive predictions include scores equal to the threshold. Results are descriptive and do not estimate the effect of retention offers.

## Carrier validation

Batch scoring has two independent modes. The sample model uses the original benchmark. Carrier validation fits from scratch in browser memory. No user study changes the public model. Use a reviewed offline build for sensitive work. Only process data authorized for this use and keep files outside the repository. Treat exported row positions and aggregate reports as confidential.

1. Select one market and provider in the template menu. Replace **all** synthetic rows. The CSV determines the study provider. Use a random stable token per person (anon_ and 8–40 lowercase ASCII letters or digits). Never include subscriber numbers, names or account IDs. Tokens detect reuse only if assigned consistently. Use one snapshot per person across all cohorts.
2. Sample active subscribers representatively. At each UTC snapshot use complete tenure months and the preceding 30 days of spend in local currency, data in GB and whole ticket counts. Enter nonnegative decimal numbers without units. Do not use later information or enrich the file with outcomes disguised as features.
3. Define churn consistently before sampling, for example service termination in the following 30 days. Enter 1 for the event and 0 for observed non-events. Exclude incomplete follow-up from labeled cohorts. Reserve blank outcomes for a later scoring cohort. Use YYYY-MM-DD. The final labeled date forms the test set. Earlier labels must mature by that date. Scoring dates must follow test maturation. Dates and duplicate tokens are checked, actual observation completeness and provenance cannot be verified automatically.
4. Each of training and test requires at least 100 rows and 10 per outcome. These are input checks, not statistical guarantees. The model applies log1p, training standardization and clipping at five standard deviations. Near-constant inputs are suppressed. Logistic regression uses 200 full gradient steps of size 0.6 on mean log loss with a 0.01 L2 gradient coefficient excluding the intercept. The test set never updates the model.
5. AUC measures ranking with half credit for ties. Compare the Brier score (mean squared probability error, lower is better) against always predicting the training event rate. Compare mean predicted and observed test risk. Neither one holdout nor a synthetic run establishes operational validity. Use independent later cohorts and investigate drift, calibration and subgroup errors before use. Scores use one-based CSV record positions excluding the header and blank lines. Clear the study or leave the view to discard the fitted results.

## Scope

This model summarizes associations with the Churn label in the repository's 7,043-row sample. There are no verified GCC customers, retention interventions, dated usage sequences or prospectively collected outcomes in this file. Never assign a carrier name, GCC validation result or future time horizon to the scores. The sample resembles [IBM's fictional telecom exercise](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113). The original CSV's provenance and redistribution terms require confirmation before redistributing the raw data. The static export omits the raw file and pickle.

## Method

* Split with stratification and seed 42 into 4,225 training, 1,409 validation and 1,409 test customers. All feature statistics, category dictionaries and K-means centers use training records only. Median imputation handles blank total charges during fitting. The form and CSV require an explicit amount.
* Use three standardized numeric inputs and seven one-hot categorical inputs. The ten fields are identical at training and inference. No customer IDs enter the model. New observations must use the schema in the downloadable example. The input bounds define the demonstration domain.
* The benchmark compares logistic regression, random forest, extremely randomized trees and histogram gradient boosting. Logistic regression was specified as the browser model for transparency and size. See lib/model.json for both validation and test results.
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

## Aggregate disclosure experiment

The Compare view links each row to Ooredoo's commercial KPI slide. The data consist of rounded mobile churn percentages for Qatar, Kuwait and Oman in Q1, H1, nine-month and full-year releases in 2024 and 2025, plus Q1 2026. These are reported snapshots with potentially overlapping measurement windows. Do not subtract the series to construct quarterly rates.

At each 2025 release the model fits one pooled linear regression on all earlier adjacent release pairs, using the previous figure alone. The objective is the sum of squared percentage-point errors plus the squared slope. The unpenalized intercept centers the fit. No target-period information is used. Compare with the immediately previous disclosure and the same reporting period one year earlier. The four rolling origins yield twelve errors per method, weighted equally. This small retrospective comparison cannot establish generalization to other networks, future reports or individual subscribers.

The 2026 check holds Q1 2026 out of fitting. It applies the [existing estimator](https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/bcd95c9/lib/reports.ts) without retuning. Its three errors are shown separately from the 2025 backtest.

## Tariff evidence

The immutable data/tariff-review.json is the [public capture](https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/2d4a9c6211d555b717d2344ae6f9bff80439f4be/tariffs.json) from 31 December 2026 at 22:56 UTC, 1 January in Dubai. Validation replays this capture at its original timestamp for the archive only. lib/evidence.ts records separate readings of operator pages for the remaining offers, including indexed pages that may predate review. The checks compare the fee, data, minutes and validity under the catalogue's assumptions. A zero duration denotes monthly billing. Promotions are excluded where identified. Where the catalogue assumes a billing cycle, confirm it with the provider. Review dates do not establish when the provider last changed its offer.

The CSV omits local entries. Blank daily prices mean no match in the loaded report or no report loaded. Daily differences use the offer's own currency. Daily coverage varies with the collection location and site availability. Check individual source links before purchase.

## Public tariff monitor

Install requirements-tariffs.txt with Python 3.14. Activate the virtual environment or point GULF_PYTHON at its Python executable. Run npm run tariffs with Node 24 after npm ci to produce .tmp/tariffs.json and .tmp/tariff-hashes.json. For JavaScript pages, install Playwright Chromium and set GULF_RENDER=1. The scheduled workflow includes this step. Each distinct source URL gets one initial request before redirects. Selected successful HTML responses with no parsed offers are also rendered in a fresh browser context. The rendered status indicates a successful match on a JavaScript page. Requests that failed or returned HTTP access errors are excluded from the browser pass. Static HTML uses a signature over visible price and allowance tokens after removing comments, scripts and styles. PDFs use whole-file SHA-256. Signature matches are change indicators only. A new or changed signature requires manual inspection before replacing the reviewed reference in data/tariff-baseline.json. Ambiguous offers, missing fields, dynamic sites and failed requests do not trigger substitutions. No access controls are bypassed.

The daily public workflow scans with read permission and uses a separate publishing job to replace only `data/tariffs.json` on `main`. It stores no subscriber inputs. Plan finder explicitly fetches that file from raw.githubusercontent.com. It verifies schema, age (72 hours maximum), source inventory, provider, exact allowances and duration, unique matching and a 50% deviation limit. Parsers cover selected HTML offers from Ooredoo in Oman and Kuwait, Virgin Mobile in the UAE, Saudi Arabia and Kuwait, Mobily, Jawwy, Salam Mobile, FRiENDi Oman and Vodafone Oman. Browser readers also cover selected Lebara, FRiENDi Saudi Arabia, Yaqoot, Batelco and Omantel plans. Identical allowances on distinct Kuwait plans require a matching plan name. A PDF match indicates unchanged file bytes only. The separate Python reader extracts tables only from the reviewed du UAE, Ooredoo Qatar and Vodafone Qatar documents whose checksums match the baseline. A replaced document requires visual review before updating its checksum. Figure 7 on page 11 of Ooredoo C11-01 edition 191 strikes through 10 in the Super 15 cell. The displayed validity periods are 7, 28, 28, 28, 28, 28 and 180 days. The parser corrects only this specific extraction artifact. The catalogue counts full-speed GB for throttled offers. The monitor date refers to the extraction, not the tariff issue date. A parser can fail if providers change markup, tax treatment or eligibility. Check terms directly before purchase. Changes to the static catalogue and deployment remain manual.
