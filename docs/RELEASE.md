# GulfSignal 10.0 release

After building, run `node scripts/verify10.cjs` and `npx playwright test final.spec.ts`. Check freshness warnings, all [46 routes](CHECKLIST.md), offline startup after installation, accessibility, low-memory rendering and scenario recovery. Compare the deployed manifest version to package.json and repeat the browser suite against production. See [recovery and rollback](V10.md#reproduction-and-recovery).

Run `npx playwright test arena.spec.ts` and check the [Arena and Studio guide](V95.md).

Run `python -m backend.scientist9 --verify` and review [the study protocol](V9.md). Run `npx playwright test scientist.spec.ts` against the build.

Run `npx playwright test universe.spec.ts` after the static build. See [simulation assumptions and weather refresh](V85.md).

See the [preservation inventory and release criteria](FINAL-ROADMAP.md). Run the Oracle checks with `npx playwright test eight.spec.ts`.

Review [the 7.6 methods](V7.md) before refreshing public snapshots. Run `node scripts/budget7.cjs` after building. Install Firefox and WebKit with Playwright for `npx playwright test --config playwright.engines.ts`.

Build from main with Node 24 and Python 3.14. Install requirements.txt in a fresh virtual environment. Run npm ci and python -m pytest tests -q. Use npx playwright install chromium to install the browser if needed. Keep raw data and uploaded CSVs outside the web export.

See [the research guide](V6.md), [the 5.0 methods](V5.md) and [the 4.0 release guide](ROADMAP.md) for research dependencies, artifact verification and recovery.

## Release criteria

The free public edition includes the six-market panel, documented provider sample, dated tariff evidence with optional daily updates, roaming examples, the GCC disclosure backtest and two separate consumer research datasets. The synthetic carrier demonstration must run without a file. User CSV tools are optional. No release criterion requires unpublished carrier records, a complete licence registry or unbroken access to third-party sites.

Run python -m backend.public_benchmark --download to reproduce the UCI study. Run the Python suite after fetching it for full reproduction coverage. The optional reproduction check skips when the source archive is absent. Never package the archive or local studies with the dashboard.

## Static builds

In PowerShell, run the following commands from the repository root. Check each exit code before continuing.

~~~powershell
npm run build
npm test
node scripts/notices.cjs
python scripts/package_local.py
~~~

Vercel publishes the static export from main at https://gulfsignal.vercel.app/. Check the production build and direct hash links after deployment. The scheduled tariff workflow updates only data/tariffs.json on main. The dashboard retrieves it directly from GitHub when a visitor requests a price check.

## Data and operation

The site runs from static files. The optional FastAPI service is for local use. No production credentials, marketing tools, paid data feeds or cloud inference are needed. Public-repository workflows use standard GitHub-hosted Linux runners. If moving to a private project, review Vercel and Actions availability before changing settings. The source monitor writes into .tmp. A changed observation requires review and a fresh release. It never sends campaigns or processes customer files.

## Evidence inventory

* 28 directory entries include brands and subsidiaries. No provider count is used as a population weight. The comparison tool shows dashes for undisclosed or unverified KPIs. Cross-group totals are not comparable.
* 190 domestic and visitor offers from 27 market and brand combinations, plus 16 roaming passes spanning all six home markets. The 28th brand, swyp, has roaming evidence only. Each example links to its published source. Archive reviewed 31 December 2026 and 1 January 2027. The Virgin Mobile Kuwait entry assumes a monthly cycle. Treat the stc Kuwait starter SIM annualization as a hypothetical repeat purchase. Some tariff documents predate this review. Listed fees can differ in tax treatment and eligibility. A whole-cycle annual scenario can buy days extending beyond day 365.
* The local file tools do not persist uploads. Language preference is stored in the browser. Site hosting still receives normal page requests. Always remove personal data before analysis.
* Automated browser checks cover the primary workflows, desktop and Arabic mobile navigation. The release has no external accessibility certification. Provider names, original terminology, some research tables and file validation details use English.
* This research project is independent of the carriers and regulators. Public reports are linked for verification. Their publication does not imply permission to reproduce entire source documents.
