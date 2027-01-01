# Signal Foundry Nexus

Nexus is a local research workstation. Python workers fit the models. The
browser sends bounded requests and displays the results. Daily runs remain
`development_simulation`. The intraday view labels historical simulations
and separately authorized paper operations. Live readiness stays `NOT_READY`.

See the [operator guide](operator-workstation.md) for the daily leaderboard,
five-model intraday replay, optional read-only account view and capital review.
The [return study](return-study.md) explains the historical evidence shown here.

[Policy Lab](policy-lab.md) gives the workstation its own historical
comparison mode. Start with the small synthetic panel to test the workflow
without credentials or market history. You can also [open saved blocks and
refit a timing panel](frequency-study.md#open-the-studies) on the same desk.
[Appearance controls](operator-workstation.md#choose-a-theme) work across
daily research, intraday views and the offline studies.

## Launch from a full clone

Follow the root README's three locked Python environment installations and two
package-context commands, then use Node 24:

```bash
npm --prefix apps/nexus ci --ignore-scripts
npm --prefix apps/nexus run build
uv run signal-foundry serve --nexus
```

Open `http://127.0.0.1:8765/nexus`. The same server owns the assets and API.
It binds only to loopback. API-only `serve` remains supported. Rebuild after
changing the OpenAPI contract. Startup rejects stale, corrupt, extra or
symlinked assets.

Nexus sends API requests to its own loopback address. Reads omit the referrer.
On a POST, WebKit can send a null Origin if the referrer is empty. The server
rejects that request. Nexus gives the browser just the root URL and applies
[the strict-origin policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Referrer-Policy#strict-origin).
This keeps the page path and query out of the request. The client omits cookies,
blocks redirects and sends its Nexus header with the JSON body. If validation
returns 403, reopen the URL printed by the server and reload the current build.
Keep the [origin checks](control-plane.md#security-boundary-and-remote-exposure)
in place.

Open [Recorded results](http://127.0.0.1:8765/nexus#results) for the
aggregate-only [comparison of learners, peers and fees](paired-research.md).
The [rolling view](operator-workstation.md#run-rolling-models) runs against
a trained three-symbol profile. Its slider and tables advance through one
historical experiment. The recorded summaries stay fixed.

For the [trading desk](trading-desk.md), open
`http://127.0.0.1:8765/nexus#trading`. Select a rule and instrument. Use
Home, End or the arrow keys on the slider to check cumulative gross and
net dollars at a closed trade. The ledger shows eight trades per page.
Each change of instrument or rule resets the cursor and page. With no
fills the desk explains which limits fired. It never draws a made-up
price path. Use `#setup` to see the next step for the current local profile.

For model training or paper controls, open `http://127.0.0.1:8765/nexus#intraday` or
choose **Open paper operations** at the bottom of the daily workspace.
**Daily research** returns to the existing form. The server command selects
[local minute training](intraday.md) or [Alpaca paper mode](paper-operations.md).
Without either flag the panel reports `not_configured`. The browser cannot
change modes, read Keychain, edit account limits or select a file path.

Select a dataset, model and strategy. Expand the panel, fold, cost and risk
controls, or edit the complete JSON configuration for model hyperparameters,
baseline selection, regime policy and seed. Unsupported optional backends are
disabled with their reason in catalog details. Bundle selection requires an
approved local bundle parent via the global `--bundles` option; inspect its
benchmark and limitations before preflight. Validation remains authoritative for
cross-field and model-specific semantics. Editing invalidates prior validation.

Run only after preflight succeeds. An ambiguous submission freezes its request
and idempotency key; **Retry same submission** retrieves that same job instead of
creating another experiment. Jobs poll serially every two seconds, stopping at a
terminal state, failure or 120 checks. **Refresh jobs** explicitly resumes
monitoring. Cancelling research is a backend job action; closing the browser only
aborts browser requests. Completed jobs expose evidence, globally ordered audit
events and two-run compatibility checks. Incompatible comparisons remain labelled.

Equity/drawdown charts use shared scales, zero references, line patterns and gaps
for missing values. Tables retain all response rows but mount windows of 40 with
keyboard-operable previous/next controls and absolute accessible row indices.
This discrete window avoids scroll-position instability for assistive technology;
it bounds DOM work independently of the API's 2,048-row/table ceiling.
Calibration remains unavailable for regression-only evidence. Hashes are verified
by the server; the browser does not claim to reproduce Python serialization.

## Compatibility and recovery

Both original package trees, CLIs, configs, algorithms and interfaces are intact.
The [parity matrix](nexus-parity.md) identifies features available in Nexus versus
retained legacy applications. Source follow-ups remain open; migration does not
erase their limitations. Never commit from the generated package Git contexts.
Future implementation PRs belong in this unified repository, with qualified links
to original issues. The source repositories remain cloneable and unarchived.

Rollback is additive: launch `serve` without `--nexus`, or revert the reviewed
workstation change. Preserve private research stores and imported source trees.

## Focused qualification

```bash
npm --prefix apps/nexus run format:check
npm --prefix apps/nexus run lint
npm --prefix apps/nexus run build
npm --prefix apps/nexus run test:coverage
npm --prefix apps/nexus audit
cd apps/nexus
npx playwright install chromium webkit
npm run e2e
```

Chromium and WebKit both load the catalog and validate a synthetic configuration
against a separate local server. The test checks the request headers and the
server response. WebKit runs this compatibility check only. These tests do
not exercise every Safari version.

Reviewed visual baselines target Chromium on macOS, including the dedicated
macOS CI job. Other platforms can run the functional/resource specifications;
their raster baselines require separate visual review. No automatic snapshot
update occurs in CI. The root required assembly gate depends on Nexus passing.

The browser checks use [Playwright assertions](https://playwright.dev/docs/test-assertions)
and axe against [WCAG 2.2 criteria](https://www.w3.org/WAI/WCAG22/quickref/), plus
keyboard, viewport, focus and reduced-motion checks. Automated checks and agent
inspection are scoped evidence, not a comprehensive human accessibility audit.

## Recorded local evidence

The [resource samples](evidence/nexus/resources.json) contain eight cold-navigation
and table-interaction measurements with environment and budgets. Renderer task
time is not host CPU; JavaScript heap is separate from the sampled sum of browser
process RSS (shared pages can be counted more than once). Navigation resets HTTP
caching but not operating-system caches. These measurements say nothing about
exchange latency, liquidity or trading capacity. The 2,048-row stress fixture is
synthetic and redistributable. Generate a new sample attachment with
`npm run e2e -- resources.spec.ts`; extract its `resources.json` attachment from
the ignored Playwright JSON report and review before replacing the reference.

The figure below documents the original measurements. Check fresh
samples against [their recorded inputs](evidence/nexus/resources.json).

![Local browser resource samples](evidence/nexus/resources.png)

The recorded local run passed 161 frontend tests with 94.24% branch coverage
and 15 Chromium tests. The new cases cover the Matrix background, keyboard
controls, contrast, motion settings, compact screens and the study results.
The bundle used 1,043,637 of 1,048,576 bytes. Generated contract checks run
before the build. Keep the size limit in mind when adding schemas.

The original workstation validation included 60 focused Python boundary/CLI/API/real-worker integration tests,
39 frontend tests with 92.02% branch coverage, a real-worker browser workflow,
axe, four theme/viewport visual goldens, bounded-table resource checks, and a
four-series chart/legend boundary test (four browser tests total).
Ten retained AlphaForge dashboard tests and 82 Signalattice console tests passed
in their independent environments. The first dashboard invocation used the root
environment and failed to import scikit-learn; the package environment corrected
that invocation without source edits. Both full source suites were deliberately
not rerun locally. Required remote suites remain enforced. Remote status is
reported on the MR, independently of these local results.

The additional CLI-before-start regression and assembly checks passed together
(77 tests, including overlapping asset cases). Black, Ruff, strict mypy,
contract/workflow drift checks and wheel/sdist builds passed.

### Catalog readiness in browser tests

The first catalog request starts AlphaForge and Signalattice in separate
processes. AlphaForge reads the model and baseline names from the same
registry the backtest service uses. It inspects the actual factories and
their parameter lists without importing scikit-learn for every visit.
Validation constructs the selected estimator before admitting a job.
That first validation can take longer when it has to load the backend.
The [setup commands](../README.md) and the Nexus job use
[uv's bytecode compilation option](https://docs.astral.sh/uv/guides/integration/docker/#compiling-bytecode)
for the two locked worker environments. This spends extra time and disk space
during installation so the first request does less work. The browser still
makes the first catalog request. Neither worker reads a saved catalog.

The browser starts a 30-second clock before navigation. It checks the first
catalog response for HTTP success and then checks the rendered controls.
Open the catalog-readiness attachment in the Playwright results if this fails.
The request, response and failure times are milliseconds since navigation
started. A null value means the browser did not observe that event before the
check ended. A request with no response leaves the HTTP status blank. These
times include browser and server work and cannot isolate worker startup.

CI retains the timings, browser JSON and failure traces for seven days.
The DOM timeout stays at 10 seconds. The synthetic browser fixtures keep their
separate 5-second navigation budget. Playwright runs without retries.

### Four-series chart accessibility

The request allows one strategy and up to three baselines. All four lines use
distinct solid/dash/dot/dash-dot patterns, with matching SVG legend swatches.
The browser regression checks computed patterns and swatch dimensions, plus axe.
The [inspected four-series fixture](evidence/nexus/four-series.png) and refreshed
resource samples are synthetic; the evidence manifest binds their bytes.
