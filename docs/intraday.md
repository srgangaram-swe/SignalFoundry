# Can a minute chart predict the next five minutes?

Start here to train on local data without an account. The workstation fits
one small model per instrument and compares it with predicting zero return.
It also estimates how much a one-share trade would have earned or lost
after costs. **This is historical simulation.** No order leaves this mode.
The same run saves a [separate rule rehearsal](trading-desk.md).
It answers a different question. A fixed rule can enter even when the
model forecasts no return large enough to cover its cost threshold.

After training a profile with three synchronized symbols, try
[Rolling models](operator-workstation.md#run-rolling-models) to compare
boosted trees, a neural network, support bands and trading policies on
later observations. The fixed fit below remains the starting point.

## Run on your own data

Complete the [checkout and Nexus build](../README.md#verify-a-checkout).
Keep vendor files on the local machine. From the repository root, choose
a fresh directory under `var/` for each dataset.

```bash
umask 077
mkdir -p var/minutes
cp -n configs/minute-study.example.json var/minutes/study.json
```

1. Put one UTF-8 CSV per symbol next to the plan. Use `AAPL.csv` for AAPL.
   The first line must be `timestamp,open,high,low,close,volume`. Each line
   has six unquoted fields. A timestamp like `2026-12-11 09:30:00` is the
   **start** of a minute in New York. Sort strictly oldest first. Use plain
   positive decimal prices, nonnegative volume and consistent highs
   and lows. Keep the original bytes once you freeze the plan.
2. Run `shasum -a 256 var/minutes/*.csv`. Match each digest to the symbol
   **in plan order**. The [example](../configs/minute-study.example.json)
   pins the exact files studied below. A different download needs a new
   plan, even when the tickers match. Record the source, retrieval time,
   adjustment convention and license privately. Use `raw` or
   `split_adjusted` consistently. These checks establish file identity.
   They cannot establish that a vendor's history was available in real time.
3. List all regular sessions in chronological order with local open and
   close times. Check holidays and early closes against the exchange calendar.
   Set `start` and `end` to the first open and last close in UTC. Put
   `selection_end` between sessions or at the first test open. Reserve at
   least four full training days and one later day for testing. Choose the
   hypothesis, split, costs and threshold **before** viewing results.
4. Run the study in Terminal or use **Train and evaluate** in Nexus. These
   commands use the same files, calculation and journal.

```bash
uv run signal-foundry --state var/analysis \
  --minute-study var/minutes/study.json study
uv run signal-foundry --state var/analysis \
  --minute-study var/minutes/study.json serve --nexus
```

Open [Model study](http://127.0.0.1:8765/nexus#intraday). Choose a symbol to see
training, validation and test errors, trading costs and recent sessions.
**Verify by replay** reads the files again and compares the report hash.
Stop the server with Control-C. The next launch can read the saved report.
Status alone shows the configured files and the last saved result. It does
not reread a CSV or check an account. Use **Verify by replay** after copying
data to a new location.

In **Daily simulated profit and loss**, each date belongs to the selected
symbol. Compare gross and net to see how much the modeled costs change the
result. Turnover includes both purchases and sales. An entry in the last
column shows what entering every complete window would have earned after
costs. A zero-trade day can still have a loss in that comparison. The
table shows up to ten recent test dates. The totals above it use all test
dates. For a nonzero amount below one cent, Nexus shows up to three
significant digits so a small loss stays visible.

The plan accepts three to five instruments, 5 to 366 scheduled dates,
a 2 to 120 minute window and up to 20,000 regular bars per instrument.
Each file is limited to 4 MiB, 100,000 lines including the header and
256 characters per row. Use a shorter interval if needed. Keep state
owner-only and use real directories. Link targets, malformed files, changed
digests, partial split days and future end dates fail closed. A day with no
usable forecast window stops the fit. If a vendor corrects history, retain
the old files and choose a new plan and directory.

## What the sample showed

We asked whether a stock's distance from its recent average helped predict
its next five-minute return. We [fixed the rule](https://github.com/srgangaram-swe/SignalFoundry/issues/20#issuecomment-8161935812)
and [corrected the sample dates](https://github.com/srgangaram-swe/SignalFoundry/issues/20#issuecomment-8161955395)
before fitting. The [public measurements](evidence/intraday/measurements.json)
cover 11,160 one-minute bars in ten sessions. The first six sessions supplied
360 training windows per instrument. Of those, 180 also received forward
validation predictions from models fitted on earlier sessions. The last
four days supplied 210 new forecasts per instrument. No windows were missing.

| Instrument | Test error, model | Test error, predict zero | Model entries | Model net | Enter every window, net |
| --- | ---: | ---: | ---: | ---: | ---: |
| AAPL | 5.1095 bp | 5.0907 bp | 0 | $0 | −$142.10 |
| MSFT | 6.5237 bp | 6.5154 bp | 0 | $0 | −$192.04 |
| SPY | 3.4837 bp | 3.4753 bp | 0 | $0 | −$302.67 |

Error is mean absolute error in basis points. One basis point is 0.01%.
Each row compares 210 predictions on the same dates and prices. The heatmap
shows how often the direction of the comparison changed across dates. The
last column pools windows, so the half-day contributes half as many forecasts.
The bars show the one-share cost of entering every time.

![The model lost narrowly to zero on all three pooled errors. Entering every window lost money after simulated costs.](evidence/intraday/forecast-errors.png)

**Decision: NO_GO.** The model lost to zero on validation and on the final
period for each symbol. No forecast cleared the 30.02 bp entry threshold.
Holding cash also earned $0 under our assumptions. With no entries we have
no evidence of fill quality, win rate or profitability. The losses on the
right apply only to a hypothetical strategy that bought every time. Changing
the threshold after seeing these numbers would require fresh evaluation dates.

Four dates around a holiday are too few to estimate a reliable long-run
error difference. The same companies and market conditions influence many
of the 630 forecasts. The windows share recent observations, and SPY holds
both companies. Treat each day as a useful check on variation. Counting
630 independent trials would overstate precision.

## How to check one prediction

Suppose the first 20 bars start at 09:30 through 09:49. At 09:50, take
the 09:49 close divided by the mean of those 20 closes, subtract one and
multiply by 10,000. That is the feature `x`. Allow a minute to process it.
The target is `10,000 × (open at 09:56 / open at 09:51 − 1)`. Repeat at
09:56, 10:02 and so on. Each position lasts five minutes. An exit must
leave ten minutes before the session closes. A gap or zero volume anywhere
from the first input minute through the exit invalidates that window.
We count skipped windows separately. Their unknown returns stay unknown.

For each instrument, standardize `x` using only the training mean and
population standard deviation. Fit `a + b z` by minimizing the average
squared prediction error plus `0.1 b²`. The intercept is the training
mean return. Because standardized `z` has variance one, the slope equals
the mean of `z × (return − a)` divided by 1.1. A constant input gives a
zero slope. Validation starts after three sessions. Each new validation
day sees only earlier sessions. After the last training day, fit once more
and keep the coefficients fixed throughout the test. There is no random
split, hyperparameter search or test-period refit.

Let `f` be cost per side in bp and `m` the desired additional margin.
Break-even requires the exit price times `1 − f/10,000` to exceed entry
times `1 + f/10,000`. The prediction must therefore exceed
`2f / (1 − f/10,000) + m`. With `f = m = 10` that is about 30.02 bp.
For each simulated one-share purchase subtract both costs from the price
change. Double and triple cost stress keep the same entries. Drawdown uses
cumulative net dollars at day end. There is no leverage or short selling.
Opens are prices recorded in bars. Queue position, spread variation, latency,
impact, borrow, taxes and partial fills are outside this calculation. It is
possible that no order could have filled at the displayed price.

## Reproduce the evidence

Source: [FirstRate Data](https://firstratedata.com/free-intraday-data),
one-minute rolling samples retrieved 2026-12-28 at 19:34:41 UTC.
We used the split-adjusted series with [Eastern timestamps](https://firstratedata.com/about/FAQ)
for December 11–24, 2026. The [exchange calendar](https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/)
sets the December 24 close at 13:00 Eastern. We held out December 21–24.
The [provider's terms](https://firstratedata.com/about/license) allow derivative
research. Raw downloads stay private.

| Archive on x01.frd-data.com | SHA-256 at retrieval |
| --- | --- |
| frd_sample_stock_AAPL.zip | `ee34df56acb62c9ff53eba5fb9d8eee4756f4285e974945b95526bbd9e2ff91f` |
| frd_sample_stock_MSFT.zip | `d217ee14895218ebcc9cd599ca4e1ee6e34efa6768a4d296a53ac5fea822d0b4` |
| frd_sample_etf_SPY.zip | `6f563df14a8ac78f429945760861a5758fd63d411facff69f8863652aba05649` |

The exact `SYMBOL_1min_sample.csv` member becomes `SYMBOL.csv`. Verify all
three member hashes in the plan. Free samples roll forward. If your hashes
differ, the new data can support a separate study. The figure can always
be regenerated from the published aggregates alone.

The [independent calculation](../foundry_build/minute_reference.py) reads
the original bytes again, builds windows by array indexing and solves an
augmented least-squares system with NumPy. It checks window counts, errors,
entries, turnover, costs and baseline P&L, with absolute tolerance 1e-8 and
relative tolerance 1e-10 for numeric comparisons. With the original pinned
inputs, use a fresh private output directory.

```bash
umask 077
out=$(mktemp -d var/check.XXXXXXXX)
uv run signal-foundry --state var/analysis \
  --minute-study var/minutes/study.json study > "$out/report.json"
uv run python -m foundry_build.minute_reference \
  var/minutes/study.json "$out/report.json" > "$out/measurements.json"
diff -u docs/evidence/intraday/measurements.json "$out/measurements.json"
```

To redraw the [figure](../foundry_build/minute_plot.py) without private data,
run `uv run python -m foundry_build.minute_plot var/forecast-errors.png`
with a fresh destination. The reference run used macOS 15.5 on arm64,
Python 3.13.11, NumPy 2.5.3, pandas 3.0.5 and Seaborn 0.13.2. Small
floating-point or font differences can occur on another platform.

The [decision record](adr/0004-minute-research.md) covers storage, complexity
and rollback. To use the same calculation with a dedicated paper feed, see
[paper setup and preview](paper-operations.md#train-and-preview-without-submitting).
