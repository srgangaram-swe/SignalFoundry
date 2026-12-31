# Run the workstation

Start with the simulator. You can inspect individual trades, compare a model with
cash and holding, and practice an order without an Alpaca account. **Live orders
are disabled. Authorized capital is $0.** The workstation never starts a trading
session when it opens.

## Choose a theme

Select **Dark**, **Light** or **Matrix** in the header. You can also use
Tab to reach a button and Space or Enter to activate it. A highlighted
button marks the active choice. Reloading starts a fresh view.

Matrix keeps the dark palette. Only the green background pattern uses
50% opacity. Text, prices and charts keep their normal contrast. Use
**Pause rain** to freeze the pattern and **Resume rain** to restart it.
The animation pauses in a hidden tab. With reduced motion enabled the
pattern stays still and the pause button disappears. Forced colors hide
the pattern entirely. The symbols are local decoration. They never read
prices, account activity or keystrokes.

## Run a stock selection and execution comparison

Open [Policy Lab](policy-lab.md#run-the-example) with a frozen panel. Select
**Run comparison** once. Read the stock ranking, then the daily ceiling to see
how much the one-share rule permits even with hindsight. Switch to **Entry
timing** to compare the same purchases. **Forecast quality** shows the error
of predicting no change and the effect of including news when available.
Running this desk excludes both account monitoring and paper controls.

Use the [longer example](frequency-study.md#open-the-studies) for the other
two views. **All test periods** lets you inspect saved five-day blocks
without waiting for another fit. Choose **Frequency & FFT** to see what
extra trading cost and whether shorter windows improved the forecasts.
Check the dates above the table after each refit. On a phone, scroll
wide tables sideways to reach the last columns.

For a disconnected practice session, run the [paper recovery drill](paper-drill.md).
It drops a synthetic receipt, restarts the client and checks cash and inventory.
It requires neither a browser nor a login.

## Inspect the comparisons

Open [Recorded results](http://127.0.0.1:8765/nexus#results) on a running
Nexus instance. Those numbers ship with the build. You can inspect the
[frozen samples](paired-research.md) without market files or model libraries.
Start with the ten new stocks, select Q-learning and move **Cost per side**
from 10 to 20 basis points. The graph reprices the original trades. The
table keeps the original charges. Changing this slider cannot place an
order, retrain a policy or change a saved experiment.

## Run a daily backtest

Install the three locked Python environments, establish the package contexts
and build [Nexus](../README.md#verify-a-checkout). Use one private state
directory per running instance. From the repository root, run

```sh
umask 077
uv run signal-foundry --state var/desk serve --nexus --port 8765
```

1. Open [Daily backtests](http://127.0.0.1:8765/nexus). The default synthetic
   dataset exercises the workflow. For an approved local historical export,
   restart with `--bundles /absolute/path/to/bundles` before `serve`.
   Choose the dataset and verify the benchmark. The first symbol is selected
   if the previous one is unavailable. The simulator excludes it from trading.
2. Choose a model and a strategy. Expand the sections for dates, trading
   costs, risk limits and validation settings. The configuration box shows
   every value. If a forest exceeds the worker budget, **Use 24 trees**
   prepares a different configuration. The failed attempt stays in the queue.
3. Select **Validate configuration**. Check the dates, symbols and warnings.
   Select **Run simulation** once. Inspect the completed job for fold
   diagnostics, costs, holdings, sensitivity and uncertainty.
4. Open [Daily leaderboard](http://127.0.0.1:8765/nexus#leaders).
   **Show comparison** filters to one group. **Use settings** replaces your
   draft with a saved model's configuration. Review and validate it again
   before submitting a new run.

The visible leaderboard checks the job index every five seconds. It reads
the newest eight successful reports on a change or on **Recheck evidence**.
It ranks by cumulative net return within one data snapshot, calendar, code
build, package environment and set of non-model settings. Repeated fits
with the same configuration must agree. Ties share a rank. A model that
stayed flat has no rank. The addressable job history remains in the queue.

The cash reference earns zero. The unranked passive basket buys equal weights
of the non-benchmark names present on the initial decision date. The same
simulator applies the execution lag, participation limit, carry and trading
costs. The basket exits with the matched group. It skips active rebalancing and
model target controls, so its risk can differ. Older jobs can lack this series.
The gap to holding uses percentage points over the entire period. The
[2% and 5% columns](#check-each-trading-day) count individual sessions.

The [optional worker setup](paired-research.md#check-the-archived-comparisons)
adds XGBoost. Histogram boosting also remains available. Check the catalog
in **Daily backtests** before selecting a model. The study
presets use 48 rounds for boosting and 24 trees for the forest models.
Review the parameters and the portfolio rule in the draft before running.
Use separate state directories to compare more than eight completed jobs.

## Run rolling models

1. Configure a [minute study](intraday.md#run-on-your-own-data) with three
   symbols. Each needs a positive-volume bar for every regular minute on
   the same exchange calendar. Use a 20-minute window, at least four
   training sessions and one to six later sessions, up to 15 total.
2. Choose **Train and evaluate**. After a successful run, open
   [Rolling models](http://127.0.0.1:8765/nexus#rolling), select a ticker
   and click **Run rolling study**. This runs a new comparison on your
   local files. It takes a few seconds on the reference machine.
3. Use **Play** or the left and right arrow keys on the slider. Every five
   seconds the replay advances to the next historical forecast. Look at the
   range and the two peer weights first. Open **Inspect the forecast** to
   see when the fit stopped using data. The early time on the chart is a
   market timestamp, separate from the replay speed.
4. Compare stock-only forecasts with peer forecasts for the same horizon.
   Select **End** for complete errors, net results and the individual fills.
   A strategy can have a forecast on every row and never qualify to trade.
   Change the ticker to start another comparison.

The workers require 96 already settled training examples per horizon. A
short session, missing bar or stale artifact can stop a fit. Check the
calendar and hashes before starting over in a separate state directory.
A missing optional learner is listed as unavailable. There is no substitute
fit. The rolling view requires an offline profile and has no broker mode.

## Replay a session

Prepare a local [minute plan and its checksummed CSVs](intraday.md#run-on-your-own-data).
Keep them in a private directory. Replace the example path and ticker below
with a plan and one symbol it contains. Stop the first server or use another
port and state directory.

```sh
umask 077
plan=/absolute/path/to/study.json
uv run signal-foundry --state var/replay --minute-study "$plan" study
uv run signal-foundry --state var/replay --minute-study "$plan" backtest --symbol BAC
uv run signal-foundry --state var/replay --minute-study "$plan" serve --nexus --port 8765
```

Open [Intraday backtests](http://127.0.0.1:8765/nexus#backtests).
Choose a ticker and select **Run backtest** to recompute the saved artifact.
The five model buttons use the same price path. **First trade** jumps to an
entry. **Resume** advances the replay every five seconds. Use the speed control,
slider or **Next fill** to move through the history. **Final results** shows
the complete daily breakdown, training-only calibration, gross and net results
and the effect of doubling costs at the same fills.

The clock counts simulated market minutes and skips nights. A model can
stay idle because an order would be too large, it ran out of order slots,
or the entry condition never fired. A missing entry has no trade P&L.
Open profit marks the position at the current minute open after the entry
charge. The exit charge applies on sale. The leaderboard uses only marks
through the displayed minute.

**Today in replay** compares the current cumulative result with the previous
session's last mark. That first reference is zero on day one. A quiet morning
shows zero even if yesterday ended with a fractional cent. At the closing
minute the display uses the reconciled daily result. Each percentage uses
that morning's simulated equity, including unused cash and past gains or
losses. Small returns keep enough digits to show their sign. Changing the
selected row leaves the strategy, position size and broker settings alone.

If a digest, plan or build changed, preserve the original files and state
together. Use a fresh state directory and rerun the study. A gap, impossible
exit or unreconciled balance blocks the comparison. The [return study](return-study.md)
explains what the sample can and cannot show.

## Check each trading day

**Daily backtests** counts days at or above 2% and 5% for each model and
for the passive basket when available. The first day starts with the initial
balance. Each later day starts at the previous close. Both counts include
the same dates. We compare equity levels before rounding. A 5% day counts
toward both goals. An idle day counts in the denominator.

In **Intraday backtests**, look beside today's replay balance to see both
dollar amounts. At the end, the daily table shows which dates reached
each goal. In **Rolling models**, open **Trades and daily returns**.
The totals there include only sessions that have closed by the replay
cursor. Rewind to the first minute and those checks disappear.

**Double costs** deducts the original charges a second time from the same
gross fills. **Without best day** removes one day's highest net contribution
and changes nothing else. Tied highs lose one occurrence. A single close
leaves no other days to compare. Neither check changes future signals or
models the prices a broker would actually fill. See the
[four-day example](return-study.md#how-to-read-the-two-goals).

The daily leaderboard adds `two_percent_days` alongside `target_days`
for 5%. A count above the session length, or more days at 5% than at 2%,
invalidates the comparison. The service makes one pass over each verified
curve. The intraday checks use one pass and constant extra space over the
completed days. Original recorded studies keep their published 5% counts.
You need the matched daily curves to count 2% hits. Rebuild the service
and client together. No order request accepts a return goal.

## Watch one account

The default [Portfolio view](http://127.0.0.1:8765/nexus#portfolio) is
disconnected. With no credentials, stay in historical replay. A connected
display contains private financial information. Only use a trusted Mac and
a dedicated account. Keep the server on loopback. Do not use screen sharing,
proxies, shared browsers or accounts with other automated clients.

For read-only inspection, select the matching **macOS Keychain** service.
Each service uses two generic password entries, with account fields
`api-key-id` and `api-secret-key`. The secret values go only in Keychain.
Use separate [Alpaca credentials](https://docs.alpaca.markets/us/docs/authentication)
for paper and live. Never paste them into a web form, environment variable,
issue, terminal command or chat.

| Mode | Keychain service | Trading host for reads |
| --- | --- | --- |
| alpaca-paper | com.signal-foundry.alpaca-paper | paper-api.alpaca.markets |
| alpaca-live | com.signal-foundry.alpaca-live | api.alpaca.markets |

Run **one** of the following in an interactive terminal. The prompt expects
the corresponding broker account number. Input is hidden. Do not enter a key.

```sh
uv run signal-foundry --state var/watch-paper serve --nexus --monitor-account alpaca-paper
uv run signal-foundry --state var/watch-live serve --nexus --monitor-account alpaca-live
```

Keep the terminal open. Go to **Portfolio**. The server binds one account
for the process. It rejects combining the monitor with paper order controls.
For a one-time terminal check, `uv run signal-foundry --state var/inspect inspect-live`
reads the live account without opening a trading path.

- The clock starts with the first fill of the current New York date. It
  includes time between trades. An empty day has no start time.
- The view shows positions, quantity, broker marks, realized and open P&L,
  and a cumulative total. It matches same-day purchases to sales first in,
  first out. A partial sale can close pieces of several purchases.
  Monitor P&L is gross of fees and taxes. Broker statements govern.
- While visible, the view requests a snapshot every five seconds, with at most
  one poll in flight. A slow broker can extend that interval. The display
  invalidates stale data after ten seconds. Use **Pause updates** or close
  the tab to stop polling. Stop the server with Control-C.
- A carried holding, unsupported activity, ambiguous fill order, changing
  position quantities or incomplete history can make the result unknowable.
  The monitor limits reads to four pages of 100 fills. At 400 or more it
  withholds the calculation. Check the broker directly whenever data is
  stale, missing or inconsistent. Never interpret a blank as a zero.

The account monitor issues reads only. A local stop cannot cancel an
outstanding broker order or flatten a position. See [Alpaca account
activities](https://docs.alpaca.markets/us/docs/account-activities) for fill
semantics and [paper operations](paper-operations.md) for the separate,
explicitly qualified paper workflow.

## Practice one order

This terminal exercise starts with an empty local book and a fictional
venue. It needs no broker configuration. Use a new private directory for
each attempt. The example below covers a purchase and a sale.

```sh
umask 077
state=$(mktemp -d)
uv run signal-foundry --state "$state" drill begin --scenario filled
uv run signal-foundry --state "$state" drill confirm
uv run signal-foundry --state "$state" drill reconcile
uv run signal-foundry --state "$state" drill confirm
uv run signal-foundry --state "$state" drill reconcile
uv run signal-foundry --state "$state" drill status
uv run signal-foundry --state "$state" drill stop
uv run signal-foundry --state "$state" drill audit
```

Run one line at a time. On each **confirm**, check for **SIMULATION ONLY**,
verify the side, symbol, one share and limit, then type the exact displayed
challenge within 45 seconds. An empty answer cancels that request. A second
order needs its own confirmation and a reconciled first order. A stop
prevents further submissions. Preserve the directory to inspect its audit.

For fault practice use `lost-ack`, `partial`, `rejected` or `outage` in a fresh
directory. After an uncertain result, inspect status and reconcile the
original order. Never resubmit to see whether the first attempt filled.
Stop the drill and inspect its audit if it cannot reconcile.

## Check readiness

Open **Capital review** with a configured study or paper profile, or run

```sh
uv run signal-foundry --state var/replay --minute-study "$plan" capital-review
```

The report checks the preserved seventeen-item inventory. Only evidence
the build can verify can count. A simulated result, a broker login, the drill
and a target hit grant no permission. A prospective paper campaign alone
requires at least 42 calendar days, 30 scheduled sessions and 20 reconciled
flat dates. Independent research, operational and account reviews still
apply. No release mandate ships in this build. There is no enable switch.

Read [the decision](adr/0006-manual-capital-review.md), [security boundaries](../SECURITY.md)
and [FINRA's day-trading risk disclosure](https://www.finra.org/rules-guidance/rulebooks/finra-rules/2270)
before interpreting any performance result. Do not use this development
build to risk capital.
