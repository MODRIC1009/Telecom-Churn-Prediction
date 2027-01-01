# GulfSignal 2 release

Build from main with Node 24 and Python 3.14. Install requirements-core.txt in a fresh virtual environment. Run npm ci and python -m pytest tests -q. Use npx playwright install chromium to install the browser if needed. Keep raw data and uploaded CSVs outside the web export.

## Release criteria

The free public edition includes the six-market panel, documented provider sample, dated tariff evidence with optional daily updates, roaming examples, the GCC disclosure backtest and two separate consumer research datasets. The synthetic carrier demonstration must run without a file. User CSV tools are optional. No release criterion requires unpublished carrier records, a complete licence registry or unbroken access to third-party sites.

Run python -m backend.public_benchmark --download to reproduce the UCI study. Run the Python suite after fetching it for full reproduction coverage. The optional reproduction check skips when the source archive is absent. Never package the archive or local studies with the dashboard.

## Static builds

In PowerShell, run the following commands from the repository root. Check each exit code before continuing.

~~~powershell
npm run build
npm test
$env:GULF_PAGES = "1"
npm run build
npm test
node scripts/notices.cjs
python scripts/package_local.py
Remove-Item Env:GULF_PAGES
~~~

The ordinary export goes to out. The repository-prefixed export goes to .tmp/pages. The Playwright config selects the matching local server. Never publish the source checkout as a website. Publish only the tested .tmp/pages contents, including an empty .nojekyll file, at the root of the gh-pages branch. Use a separate checkout of that branch for updates and preserve history. The Pages site uses branch publishing. Validate the root document, styles, JS chunks and direct hash links after publishing. If a release fails, revert the release commit in gh-pages and wait for the previous build to finish. Source pushes do not automatically replace the website.

## Data and operation

The site runs from static files. The optional FastAPI service is for local use. No production credentials, marketing tools, paid data feeds or cloud inference are needed. Public-repository workflows use standard GitHub-hosted Linux runners. If moving to a private project, review Pages and Actions availability before changing settings. The source monitor writes into .tmp. A changed observation requires review and a fresh release. It never sends campaigns or processes customer files.

## Evidence inventory

* 28 directory entries include brands and subsidiaries. No provider count is used as a population weight. The comparison tool shows dashes for undisclosed or unverified KPIs. Cross-group totals are not comparable.
* 190 domestic and visitor offers from 27 market and brand combinations, plus 16 roaming passes spanning all six home markets. The 28th brand, swyp, has roaming evidence only. Each example links to its published source. Archive reviewed 31 December 2026 and 1 January 2027. The Virgin Mobile Kuwait entry assumes a monthly cycle. Treat the stc Kuwait starter SIM annualization as a hypothetical repeat purchase. Some tariff documents predate this review. Listed fees can differ in tax treatment and eligibility. A whole-cycle annual scenario can buy days extending beyond day 365.
* The local file tools do not persist uploads. Language preference is stored in the browser. Site hosting still receives normal page requests. Always remove personal data before analysis.
* Automated browser checks cover the primary workflows, desktop and Arabic mobile navigation. The release has no external accessibility certification. Provider names, original terminology, some research tables and file validation details use English.
* This research project is independent of the carriers and regulators. Public reports are linked for verification. Their publication does not imply permission to reproduce entire source documents.
