# How much can a better entry save?

Picking a stock and choosing when to buy it are separate decisions. If two
strategies trade different stocks, the more profitable one could just have
picked a better stock. Policy Lab holds the orders fixed for the timing
test. It also shows how much each method earned after both fees.

![The synthetic example compares gross and net results, then daily savings for the same purchases](evidence/workstation/policy.png)

The [synthetic example](evidence/workstation/policy.json) makes that
distinction visible. Buying immediately on 45 scheduled occasions lost
\$0.7985. Q-learning saved about \$0.0432 across all 45 orders. The resulting
loss was \$0.7552. The simulated prices contain persistent trends by design.
Use this example to check the software. It says nothing about an investment.

For opening breakouts, first-hour signals and faster decisions,
see [the morning and timing guide](frequency-study.md). It includes a
five-day example you can refit, an archive you can inspect without training
again and a comparison of 16, 32 and 64-minute windows.

## Run the example

Use the repository root, Python 3.13, Node 24 and a new local directory.
Install the [locked environments and source contexts](../README.md#verify-a-checkout)
first. The default case uses the histogram gradient booster in the research
worker. It needs no account, market data, web service or model download.

```bash
umask 077
mkdir -p var
work=$(mktemp -d var/policy.XXXXXXXX)
uv run python -m foundry_build.policy_fixture "$work/example"
uv run signal-foundry --state "$work/state" --policy-plan "$work/example/study.json" policies > "$work/result.json"
npm --prefix apps/nexus ci --ignore-scripts
npm --prefix apps/nexus run build
uv run signal-foundry --state "$work/state" --policy-plan "$work/example/study.json" serve --nexus
```

Open [Policy Lab](http://127.0.0.1:8765/nexus#policies). Choose **Run
comparison**. Changing tabs only changes the view. A new run refits from
scratch. Stop the server with Control-C. Keep historical reports private,
including screenshots and browser exports. They contain symbols, dates,
simulated transactions and prices.

1. **Stock selection.** Check the number of days in cash, completed trades,
   net dollars and drawdown. Choose a method and a date to inspect the
   ledger. Compare it with cash and the separate passive purchase. A positive
   day counts as a win. A target day needs at least \$10 after charges,
   including both sides of every trip. One favorable day can dominate a
   sparse strategy. Look at the result without that day and at twice the fees.
2. **Entry timing.** The first eligible stock in the fixed list supplies a
   purchase at every arrival. The four schedules buy the same share and sell
   it at the same time. Shortfall is the extra purchase cost against immediate
   entry. Negative shortfall means the delayed purchase cost less. If entry
   or exit cannot be checked, the affected method has no final balance.
3. **Forecast quality.** Compare test errors with predicting zero change.
   A positive rank correlation means forecasts tended to put stronger
   performers first. Even a correct ranking can pick a loser if every stock
   falls. Check whether enough predicted gains cleared costs to test the
   strategy on a useful number of days.

The default fixture has eight warm-up days and two test days. To reproduce
the chart with the optional XGBoost backend, stop the server and use the
same shell. These commands keep the original environments separate. The
worker includes the optional locked ML libraries for this comparison.

```bash
uv sync --project packages/alphaforge --locked --extra dev --extra data --extra ml
uv run python - "$work/five" <<'PY'
import sys
from pathlib import Path
from foundry_build.policy_fixture import make_fixture

make_fixture(Path(sys.argv[1]), backend="xgboost", test_days=5)
PY
uv run signal-foundry --state "$work/state" --policy-plan "$work/five/study.json" policies > "$work/five.json"
uv run python -m foundry_build.policy_plot --fixture-report "$work/five.json" "$work/check.json"
cmp "$work/check.json" docs/evidence/workstation/policy.json
MPLBACKEND=Agg uv run python -m foundry_build.policy_plot "$work/chart.png"
```

The exporter accepts only the five-day synthetic panel, its fixed plan
identity and XGBoost. The chart draws from the checked-in aggregate.
Review any numerical difference before comparing runs. Keep the original
outputs. The reference used macOS arm64, Python 3.13.11, worker NumPy 2.5.1,
scikit-learn 1.9.0 and XGBoost 3.3.0. The renderer used NumPy 2.5.3,
Seaborn 0.13.2 and Matplotlib 3.11.1. The root and optional package
[dependency qualifications](qualification.md) still block release.
Do not load external models or expose the workstation as a network service.

## What the worker sees

The [plan](../signal_foundry/trading/policy_lab/plan.py) fixes every input.
Create one owner-only directory per comparison. Use three to fifteen
distinct symbols and full trading dates confirmed by the exchange calendar.
The plan checks valid weekdays. The operator has to verify holidays and
early closes. Supply eight to twenty prior sessions and one to five test
sessions. Set the source to `historical` only for actual historical records.

| Plan field | Meaning |
| --- | --- |
| version | selection-execution-1 for the original comparison. Add the opening or first-hour test by choosing selection-opening-1 or selection-technical-1 with twenty prior sessions. |
| backend | xgboost or histogram, selected before the run |
| symbols, digests | Fixed symbol order and one lower-case SHA-256 of each file's exact bytes in that order |
| days, test_days | Increasing YYYY-MM-DD dates and number of trailing dates to score |
| source | fixture or historical |
| event_digest, event_model | Both null when news is unavailable. Otherwise use the events file hash and the matching source described below |

Use one SYMBOL.csv per stock. The first row is
`date,minute,open,high,low,close,volume`. Minute 0 is 09:30 New York time.
Minute 389 is 15:59. Write rows in time order with positive decimal prices
and whole-share volume. Missing rows and zero volume leave a gap. Never
carry yesterday's close forward. A malformed row or digest mismatch stops
the run. Pin the feed, adjustment policy, retrieval time, raw pages, session
calendar, revisions, symbol history and observed gaps in a private manifest.
Hashes pin inputs. They cannot verify point-in-time eligibility, licensing,
corporate actions or completeness of the underlying history.

### News and sentiment

Use the [historical reader](paper-operations.md#collect-headlines-for-research)
in its own disabled, unbound profile. A completed pagination sequence
does not establish the date range the feed actually covers. Mark missing
coverage unavailable. Never substitute an empty sentiment feed for data
that the provider did not supply.

The optional [scorer](../foundry_build/policy_text.py) runs as a separate
offline preprocessing step. It loads only verified bytes for
[DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13).
The reference used the ONNX CPU runtime 1.32.0, tokenizers 1.0.1 and NumPy
2.6.0 outside the application environments. Supply the pinned model.onnx
and tokenizer.json locally. Never run repository-supplied model code or send
a headline to an inference service. The model estimates English sentence
tone from a movie-review task. It has no training objective for prices,
company-specific impact or the length of a market reaction.

- Keep only the latest available version of each source, article ID and
  linked symbol. A later revision cannot supply the text at the earlier
  publication time. Keep the provider's original symbol list for the screen.
- Require a single provider symbol and a company alias or explicit cashtag
  in the headline before applying tone. The fixed alias list is specific
  to the reference universe. Review that mapping before a new study.
  Count the other linked records without assigning them a positive,
  neutral or negative label.
- The tokenizer keeps at most 128 tokens including start and end markers.
  Score up to 16 texts per batch. The signal is positive probability minus
  negative probability. It ranges from -1 to +1. A lag of five minutes after
  the latest update helps with publication timing but cannot reconstruct
  a delivery timestamp or recover missing versions.
- Store a bounded JSON array in `events.json`. Each object has only
  `key` (a unique SHA-256 for the source, article and stock), `symbol`,
  `created`, `updated` (both with explicit UTC offsets) and `tone`
  (a number or null). Use `distilbert-sst2-714eb0fa` in historical plans.
  Synthetic plans use `fixture`. Keep only associations available from
  24 hours before the first open through the last session, excluding the
  last close. Maximum 20,000 associations and 4 MiB.
- The first news model adds two log-one-plus counts over the previous
  24 hours, covering all linked stories and the subset scored. The second
  keeps those counts and adds mean signed tone. The price-only model,
  counts model and tone model use exactly the same bootstrap draws.

## From the last completed bar to a sale

The first decision comes at 09:50 Eastern after twenty completed minutes.
The simulated purchase uses the open at 09:51. A fixed sale follows at
10:21. Repeat every forty minutes through 15:11 for nine decisions. The
passive reference buys the first symbol at 09:51 and sells at 15:41.
No positions roll into the next day.

[Features](../signal_foundry/trading/policy_lab/features.py) include price
moves, volatility, activity, relative ranks and covariance and correlation
with the equal-weight minute return of the available stocks, including the
stock itself. Each eligible name needs a complete lookback and a prior
close no higher than \$90. Every two hours, refit using up to twenty prior
sessions and fully realized examples from today. A label must settle
strictly before the refit. Later missing prices never decide eligibility.

The [tree comparison](../signal_foundry/trading/policy_lab/boost.py) predicts
30-minute gross returns in basis points. Raw and robust boosting both
use 48 rounds, depth two and a learning rate of 0.05. The robust fit clips
features and targets at the training 1st and 99th percentiles and uses
median and interquartile scaling on the features. The forest uses 48
bootstrapped trees of depth at most five. The bagged model averages four
robust boosts, each resampling entire dates. Fit each transform again on
its draw. Seed 17, date and decision minute determine independent streams
for bootstrapping and the actor. Compute errors on the original returns.

For a buy price B and sale S, the dollar result is S minus B minus 0.001
times their sum. A trade needs about 20.02 basis points to break even.
Add 10 basis points of margin. Choose the largest positive forecast excess
over this hurdle times the last price, using symbol order to break ties.
Otherwise hold cash. The momentum rule uses the strongest preceding
twenty-minute percentage move above the same hurdle.

### Timing the same order

The [timing simulator](../signal_foundry/trading/policy_lab/execution.py) can
buy now or wait a minute, up to five minutes. Waiting earns the decline in
the fee-inclusive purchase price, measured in basis points of the original
arrival. These increments add up to the savings against immediate entry.
The sale time never moves. The two bagged timing variants use the same
stock picks as bagged boosting. The separate fixed test gives all four
timing policies a full schedule even when boosting stays in cash.

Q-learning estimates a wait value backwards for each delay and 18
combinations of one-minute direction, five-minute direction and activity.
Buying locks in zero additional savings. Unseen states and ties buy now.
The simulation can observe both actions on historical prices because it
assumes no market impact. It cannot make that assumption about a real order.

[Proximal policy optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
uses a logistic wait probability and a ridge value baseline. Each of 12
rounds samples fresh training paths until purchase. There are at most four
updates per round. The clipped objective uses 0.2 and rejects a step above
0.02 mean Bernoulli KL divergence from the sampling policy. Testing uses
a fixed decision at probability greater than one half. The training reward
is an optimization diagnostic. Only later simulated cash flows can show
a saving on test data.

### What could have been possible?

After all trades, [a separate calculation](../signal_foundry/trading/policy_lab/feasibility.py)
looks at the eventual sale price and chooses the best of all stocks and
six possible entry minutes in each slot. It skips every loss. It keeps
the price limits and fees but ignores eligibility screens and the loss stop.
This is an upper bound for that one-share grid only. A missing candidate
price makes that day's bound unknown. Neither the passive reference nor a
different time grid is subject to it. This calculation never selects a trade.

## Audit a run

Use `POST /api/v1/policies` with the workstation's standard local client
header and an empty JSON object. Only the startup command can select a
panel. No account, article, model, order or path belongs in that request.
This is a synchronous calculation outside the daily queue. One comparison
can run at a time. A second receives 429. The worker has a 150-second wall
limit. Leaving the tab or reaching the browser timeout discards the view
and can leave the worker occupied until it returns. Restart after correcting
a changed plan. Keep each prior study alongside its matching source,
worker environment and output.

Use `GET /api/v1/policy-history` to read the optional stock archive.
`GET /api/v1/pace` reads the timing archive and `POST /api/v1/pace`
refits the timing plan using the same empty body. The two refit routes
share one slot. The client allows 120 seconds for a timing refit and
30 seconds for a stock comparison. Supply the [plan and archive options](frequency-study.md#open-the-studies)
on the command line. A missing archive leaves the refit available if its
plan was configured. The client never picks a server file.

Every book starts with \$500. No leverage, borrowing, shorts or fractional
shares. Keep one share at a time, at most 90 orders in five test days and
\$100 per order, including sales. The \$25 stop considers an adverse intraday
low, the closeout result and losses carried into the day. A gap or a limit
failure stops that method. Preserve the unresolved order and mark later
ones unrun. Never treat a failed exit as cash. The parent and browser
check the simulated dollar ledger and the matching purchase and sale records.

[Aggregate checks](../foundry_build/policy_reference.py) reject unranked
runs, overlapping dates and mixed configurations. Use equally long test
blocks. Report average daily net on the fixed initial balance, days in
cash, time invested, turnover, round trips, concentration, drawdown and
cost sensitivity. Joining daily dollar results across reset books shows
an additive path. There is no compounding. The second cost scenario
reprices the same trades. It leaves all decisions unchanged.

Pair differences within the same test block. The reference protocol uses
five-session blocks, 10,000 block bootstrap draws and unadjusted 95%
percentile intervals. For each of four planned comparisons, use two-sided
sign flips of the paired block differences and multiply the p-value by four,
capped at one. At least six blocks are needed. Enumerate all sign patterns
through sixteen blocks. More blocks use a seeded Monte Carlo approximation.
The training windows overlap. Changes in volatility or serial dependence
can violate the assumptions behind these exploratory checks.

### Check a complete series

The report records the project digest, study digest, worker package digest,
Python version and library versions. Retain the matching worker lock and data
receipts. The summary checks the inputs again and rejects mixed workers,
overlaps or disordered test dates. Run this example in the shell above.
For a longer series, supply the reports in chronological order after the
output name. Use a new output path each time. Keep the summary private too.

```bash
MPLBACKEND=Agg uv run python -m foundry_build.policy_distribution "$work/blocks.png" "$work/five.json"
uv run python - "$work/summary.json" "$work/five.json" <<'PY'
from dataclasses import asdict
from pathlib import Path
import sys

from foundry_build.policy_reference import contrast, summarize
from signal_foundry.boundary import encode, read_file
from signal_foundry.trading.policy_lab.contracts import PolicyReport

reports = [
    PolicyReport.model_validate_json(read_file(Path(p), 512 << 10))
    for p in sys.argv[2:]
]
summary = summarize(reports)
summary["timing"] = asdict(contrast(reports, "ppo_timing", "immediate"))
with Path(sys.argv[1]).open("xb") as target:
    target.write(encode(summary))
PY
```

In the left plot, every blue dot is a test day, including days in cash.
Compare the green diamonds with the dashed daily goal. A missing diamond
means a price was unavailable. The [panel check](../foundry_build/policy_bound.py)
also calculates the immediate-only ceiling directly from the study plans.
On the right, each circle is the average daily saving in one test block
relative to buying immediately. The diamond averages those blocks. An
improvement here can still leave the trading strategy with a loss.

For a local resource check, two concurrent command-line workers on an Apple
M4 replayed 44 historical panels in 138 seconds. Each panel had 15 stocks,
20 preceding sessions and five test sessions. All used the XGBoost stack
above, seed 17 and one thread per numerical library. Some panels included
precomputed news features. Elapsed time per job including startup was 6.49 s
at the median, 7.09 s at p95 and 7.28 s at p99. The largest reported child
resident set was 243 MiB on macOS. It measures a single process, excluding
the separate news scorer. These figures describe one machine and one mix
of panels. The UI admits one comparison at a time. Input files, timings and
results from licensed histories stay local.

### Interpretation

Minute opens do not tell us the executable bid, ask, depth, queue position
or partial fill. The assumed charges cover neither measured impact nor taxes.
An example, a historical replay and the [paper drill](paper-drill.md) cannot
approve a strategy. [Alpaca's paper environment](https://docs.alpaca.markets/us/docs/paper-trading)
also has execution limitations. Keep the profile disabled until the
[research, operational and approval requirements](operator-workstation.md#check-readiness)
are met.
