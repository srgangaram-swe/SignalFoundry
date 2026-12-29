# What would the rules have traded?

The desk replays two rules against historical minute bars. Pick a symbol,
switch between momentum and mean reversion, then move the slider to a
closed trade. Compare the gross line with the net line. If they diverge,
the difference is the modeled cost of buying and selling. The table below
shows each entry and exit in New York time. No broker connection is involved.

For the five-model comparison, per-minute holdings and daily targets, open
[Intraday backtests](operator-workstation.md#replay-a-session). The original
two-rule view stays available for checking individual decisions.

## Open the desk

Build [Nexus](../README.md#verify-a-checkout) and follow the [minute file
instructions](intraday.md#run-on-your-own-data). Put the plan and matching
files in a private directory. Use one directory per sample. The
[first plan](../configs/minute-study.example.json) covers AAPL, MSFT and SPY.
The [second plan](../configs/minute-rehearsal.example.json) covers BAC, F
and T. The examples pin specific input hashes. They contain no prices.

From the repository root, run the following for the second sample.
Replace `var/second` with the directory containing your own plan if needed.

```bash
umask 077
mkdir -p var
out=$(mktemp -d var/desk.XXXXXXXX)
minute_desk() {
  uv run signal-foundry --state "$out/state" \
    --minute-study var/second/study.json "$@"
}
minute_desk study > "$out/study.json"
minute_desk rehearsal > "$out/ledger.json"
minute_desk serve --nexus
```

Open the [trading desk](http://127.0.0.1:8765/nexus#trading). The first
command fits the model and saves the two rule simulations in one artifact.
The second reads that artifact without fitting again. In **Model study**,
**Verify by replay** recomputes the artifact from the pinned inputs.
Use Control-C to stop the server. Retain the printed directory name from
`echo "$out"` to reopen the same state later. For an account check, use
[Paper setup](paper-operations.md#setup-and-account-binding) in a separate
profile. The browser cannot switch the data source.

## What happened

**Neither rule earned more than cash after costs.** We fixed the
[rules and symbols](https://github.com/srgangaram-swe/SignalFoundry/issues/24)
before running this comparison. Six instruments each contributed 3,720
regular-session bars. We reserved December 21–24, 2026 for testing, including
the early close on December 24. That left six earlier sessions for the
[separate forecast](intraday.md#how-to-check-one-prediction). The rules
have no fitted coefficients. We included the second sample to exercise
whole-share orders under the same $100 cap.

![Net dollars on each date and full-period gross, cost and net dollars for every run that traded.](evidence/rehearsal/net-result.png)

Each row is an independent run with its own budget. Dollar values below
are closed-trade totals over four dates, calculated before rounding.
A block counts one minute when a limit prevented an entry. A continuing
signal can block repeatedly. No broker saw these requests.

| Instrument | Rule | Round trips | Size blocks | Budget blocks | Net USD | Passive USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AAPL | Momentum | 0 | 109 | 0 | 0.00 | −1.13 |
| AAPL | Mean reversion | 0 | 124 | 0 | 0.00 | −1.13 |
| MSFT | Momentum | 0 | 167 | 0 | 0.00 | −6.28 |
| MSFT | Mean reversion | 0 | 197 | 0 | 0.00 | −6.28 |
| SPY | Momentum | 0 | 59 | 0 | 0.00 | −1.35 |
| SPY | Mean reversion | 0 | 53 | 0 | 0.00 | −1.35 |
| BAC | Momentum | 50 | 0 | 0 | −4.75 | 0.18 |
| BAC | Mean reversion | 27 | 0 | 0 | −2.48 | 0.18 |
| F | Momentum | 50 | 0 | 98 | −1.15 | 0.46 |
| F | Mean reversion | 50 | 0 | 0 | −1.12 | 0.46 |
| T | Momentum | 47 | 0 | 0 | −2.28 | 0.07 |
| T | Mean reversion | 35 | 0 | 0 | −1.75 | 0.07 |

Three runs earned a small amount before costs. For example, F mean
reversion earned $0.1305 gross on $1,251.2703 of turnover. At 10 basis
points per side, trading cost $1.2512703. That leaves a loss of $1.1207703.
Break-even on the same fills would require about 1.04 bp per side. We have
no quote or fill data to support that assumption. The daily zeros also
need context. F momentum used its 100 order slots before December 24.

The [measurements](evidence/rehearsal/measurements.json) include all 12
runs, daily balances, cost stress, closed drawdown, missing windows and
unresolved positions. Each run observed 1,260 decision minutes, with no
gaps or open inventory at the end. The six runs that traded completed 259
round trips in total. A single account would share its limits across symbols.
Adding these balances would give a misleading portfolio result.

The [original](evidence/intraday/measurements.json) and [additional
forecast results](evidence/rehearsal/forecast.json) compare a fitted Ridge
model with predicting zero. Each instrument had 210 held-out predictions.
The model's mean absolute error was higher on every instrument, and none
of the 1,260 predictions cleared the cost hurdle. These are five-minute
forecasts. The rule simulations make decisions once per minute.

## How to check a decision

1. For the first 09:51 open, use the 20 closes from minutes starting at
   09:30 through 09:49. Leave the 09:50 minute for processing. Divide the
   last eligible close by the mean, subtract one and multiply by 10,000.
2. Momentum targets one share above +10 bp. Mean reversion targets one
   below −10 bp. Equality and all other values target cash. Trade only when
   the target changes relative to the holding. Use the recorded open as a
   hypothetical fill. Target cash from ten minutes before the close.
3. Apply the order limit of $100 and gross exposure limit of $500.
   Reserve one exit slot for each held symbol before a purchase. The 100
   slots cover the entire run. The $25 loss check compares marked equity
   with the higher of the start-of-day and initial balances. A breached
   limit, gap while invested or blocked exit halts the affected run.
   Report remaining inventory separately. Closed totals omit open risk.
4. Gross dollars equal sale proceeds less purchase cost. Subtract 0.001
   times their sum for modeled costs. For stress tests double and triple
   that rate on the same fills. Drawdown measures the decline from the
   highest cumulative net balance at a closed trade, starting at zero.
   The cash baseline earns zero. The passive comparison holds one share
   from 09:51 to the closing buffer every day, pays both costs and ignores
   the order cap. An absent endpoint makes that comparison unavailable.

The market days overlap earlier work. The instruments were chosen to check
the software. The four dates, one of them shortened, tell us little about
new market conditions. The results do not establish a point-in-time universe,
an investable return or a chance of profit. The runs assume enough cash.
Completed bars cannot tell us the executable bid, ask, queue position,
partial fills, actual latency, taxes or market impact. A missing or
zero-volume minute invalidates the simulated observation. A real order
would face additional account and quote checks. The correct decision here
is **NO_GO**. Collect independent dates and execution evidence before
considering a strategy change.

## Reproduce the comparison

We used [FirstRate Data](https://firstratedata.com/free-intraday-data)
split-adjusted minute samples, December 11–24, 2026. See the [original
archive hashes and exchange calendar](intraday.md#reproduce-the-evidence).
The three additional samples came from x01.frd-data.com at 22:26:37–38 UTC
on December 28, 2026. Keep the source bytes private under the
[provider terms](https://firstratedata.com/about/license).

| Archive | SHA-256 at retrieval |
| --- | --- |
| frd_sample_stock_BAC.zip | `ee1558eefff12d42790350cd7f1e6f93a121bfaa89d8fe942938d62e45a1e41f` |
| frd_sample_stock_F.zip | `e990ddde9e29fd8fc9d8740e34954c116a5ae842398fb0897eff8c4bb12fbdec` |
| frd_sample_stock_T.zip | `726dde80ffe429d9cfdb244596cbd476eeb255fa456fc227812240e7d39db63e` |

Use the unchanged `SYMBOL_1min_sample.csv` member as `SYMBOL.csv`.
Check the member hashes in each plan. These samples roll forward. Different
bytes need their own experiment. With the two original sets under
`var/first` and `var/second`, run these commands with the locked development
environment. A new code version changes the artifact identity even if the
dollar amounts stay identical.

```bash
set -eu
umask 077
out=$(mktemp -d var/verify.XXXXXXXX)
for sample in first second; do
  for op in study rehearsal; do
    uv run signal-foundry --state "$out/$sample" \
      --minute-study "var/$sample/study.json" "$op" > "$out/$sample.$op.json"
  done
  uv run python -m foundry_build.minute_reference \
    "var/$sample/study.json" "$out/$sample.study.json" > "$out/$sample.forecast.json"
done
uv run python -m foundry_build.replay_reference \
  var/first "$out/first.rehearsal.json" var/second "$out/second.rehearsal.json" \
  > "$out/measurements.json"
diff -u docs/evidence/rehearsal/measurements.json "$out/measurements.json"
diff -u docs/evidence/intraday/measurements.json "$out/first.forecast.json"
diff -u docs/evidence/rehearsal/forecast.json "$out/second.forecast.json"
```

The [independent check](../foundry_build/replay_reference.py) rereads
the CSVs, recomputes every rolling mean from scratch and debits purchases
before crediting sales. It compares every timestamp, exit reason and
trade amount, both block counts, turnover, stress results, the passive
reference and closed drawdown. Numeric tolerances are 1e−10 absolute and
1e−12 relative. This check is specific to complete one-share runs. It
rejects incomplete examples. The [Seaborn figure](../foundry_build/replay_plot.py)
needs only public aggregates. Run
`uv run python -m foundry_build.replay_plot var/desk-results.png`
with an unused destination. We ran these deterministic checks on macOS
arm64 with Python 3.13.11 and Seaborn 0.13.2. See the
[design and recovery notes](adr/0005-rule-rehearsal.md).
