# What did we earn after the extra trades?

Buying a dip more often gives a strategy more chances to be right. It also
creates a new round of costs each time. In our five-day **synthetic** check,
the minute-by-minute rule gained \$0.24 before charges. It spent \$2.83 to
trade 45 times and finished \$2.59 below its starting balance. Compare that
with the slower rule and with holding cash. Even beating another trading rule
can leave the account poorer.

![Artificial prices. Trading frequency, costs and five-minute forecast errors for the same test days.](evidence/workstation/frequency.png)

These [inputs](evidence/workstation/studies.json) contain only artificial
data. The examples below let you reproduce the figures and check the
assumptions. You need no account, credentials or external market feed.

## Open the studies

Use the [root setup](../README.md#verify-a-checkout), including both worker
contexts and the Nexus build. Run these commands at the repository root in
one shell. Each panel has five artificial stocks, twenty earlier sessions and
five test sessions. The optional ML packages belong in the AlphaForge worker.

```bash
umask 077
mkdir -p var
D=$(mktemp -d "$PWD/var/studies.XXXXXXXX")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv sync --project packages/alphaforge --locked --extra dev --extra data --extra ml
for name in opening technical pace; do
  uv run --locked python -m foundry_build.policy_fixture "$D/$name" "--$name" --test-days 5 --xgboost
  verb=policies
  if [ "$name" = pace ]; then verb=pace; fi
  uv run --locked signal-foundry --state "$D/state" --policy-plan "$D/$name/study.json" "$verb" > "$D/$name.json"
done
saved=$(uv run --locked python -m foundry_build.policy_history "$D/studies" --window example "$D/technical.json")
timing=$(uv run --locked python -m foundry_build.pace_reference "$D/timings" "$D/pace.json")
uv run --locked signal-foundry --state "$D/state" --policy-plan "$D/technical/study.json" serve \
  --policy-history "$saved" --pace-plan "$D/pace/study.json" --pace-history "$timing" --nexus
```

On a fresh installation, finish the CLI runs above before opening
[Policy Lab](http://127.0.0.1:8765/nexus#policies). The first load of the
numerical libraries can take longer than a later refit. The browser waits
up to 30 seconds for a stock comparison and 120 seconds for an explicit
timing refit. A client timeout clears the result and does not prove the
worker stopped. Verify that it finished before requesting another run.
Use the saved comparisons for inspection without fitting anything. For
shutdown failures, follow the [worker checks](control-plane.md#resource-and-failure-policy).

* **All test periods** opens the saved results. Choose a period and then a
  date range to see its decisions. **Back to periods** returns to the list.
  **Refit startup panel** recomputes the one panel supplied at launch.
* **Frequency & FFT** opens the timing archive. **Trading costs** compares
  the two schedules. Change the cash rule, select a strategy and pick a
  session to check individual purchases, sales and balances. **FFT & STFT**
  compares forecast errors. **Perfect hindsight** shows how much the
  timing rules limit the best possible day. Start with the tested exits,
  then compare the same exits without costs and a wider choice of trades.
* **Refit timing block** runs the startup timing plan. The date line changes
  to the block being shown. A refit never overwrites an archive. Return to the
  study overview to open the saved results again.

The artificial opening and technical tests cover the same dates. Keep them
in separate archives. Stop the server with Control-C, then run the following
in the same shell to inspect **Opening trades** after **Run comparison**.

```bash
uv run --locked signal-foundry --state "$D/state" --policy-plan "$D/opening/study.json" serve --nexus
```

Stop it again before continuing. To rebuild all three charts in the new directory,
run the following commands once. The exporter checks the three fixed plans,
the fixture source, the worker identities and each report. It refuses
historical panels. The renderer preserves existing files.

```bash
uv run --locked --extra dev python -m foundry_build.study_examples "$D" "$D/studies.json"
MPLBACKEND=Agg uv run --locked --extra dev python -m foundry_build.study_charts "$D/studies.json" "$D"
cmp "$D/studies.json" docs/evidence/workstation/studies.json
```

Inspect any difference before comparing outputs across machines. The
[reference environment](policy-lab.md#run-the-example) uses CPU XGBoost
3.3.0, Python 3.13.11, NumPy 2.5.1 in the worker and seed 17. The charts
show a software check on invented paths. Five dates cannot establish a
repeatable gain.

## Before comparing returns

Each block starts at \$500. A round trip buys one share, then sells that
share. No shorts, margin or overlapping positions. A \$40 purchase and \$40
sale cost \$0.08 in total at 0.10% per side. A basis point (bp) is 0.01%.
To break even after both charges, the sale price must rise by about 20.02 bp.
For a forecast to trigger a trade we require another 10 bp. The score is

```text
hurdle in bp = 2 × 10 / (1 − 10 / 10,000) + 10
score in dollars = last close × (predicted gross bp − hurdle) / 10,000
```

A winning day earns more than zero. A target day earns at least \$10 net,
which is 2% of the original \$500. Keep days in cash in both denominators.
Sum dollar gains across independent blocks. Resetting a book every five
sessions rules out interpreting this sum as a compounded balance. Twice the
cost and the result without the best day are sensitivity checks on the same
trades. They do not replay the decisions under a new cost schedule.

A missing required fill or price path makes the affected method incomplete.
A skipped day after failure has no return. Count neither as a zero. A method
that deliberately stays in cash earns zero. When comparing complete blocks
only, disclose which dates dropped out. A gap may be related to liquidity.

## Two ways to use the morning

![Synthetic opening decisions and first-hour strategies, with cash and cost comparisons over five days.](evidence/workstation/morning.png)

Use the [same minute file format](policy-lab.md#what-the-worker-sees) for
both. The plan version picks the extra experiment. Each uses twenty prior
sessions and one to five test sessions. Both add a **separate** one-trade
study to the original nine scheduled decisions. Their balances never mix.
All clocks below use New York time. A sale uses the 15:50 open unless a
breakout stop triggers sooner.

### What did the opening five minutes tell us?

Set the version to `selection-opening-1`. The first comparison buys the
first stock in the fixed list at 09:36. The others use the following rules.

* **Breakout.** At 09:35, require a start of at least \$5, a gain over the
  first five minutes, and a last close no higher than \$90. Over the previous
  fourteen sessions require mean daily volume of at least one million shares
  and mean daily true range above \$0.50. Each reference day needs the first
  five bars, the closing bar and at least 380 observed minutes. True range
  also needs the preceding close. Missing bars can understate the daily
  extremes and volume.
* **Which breakout?** One rule watches the first qualifying stock. The
  other watches the largest ratio of opening volume to its own fourteen-day
  opening average, provided that ratio is at least one. From 09:35 through
  10:29, wait for a minute close above the high of the first five minutes.
  If the 09:42 bar confirms, it completes at 09:43 and entry uses the 09:44
  open. A low at least one tenth of the daily average true range below
  entry triggers a sale with the same delay, capped at 15:50. The fill can
  be worse than the stop. No break means cash.
* **Common forecast or nine groups.** Use complete five-minute histories
  ending at or below \$90. Split the median opening move at −10 and +10 bp,
  and each stock's move relative to that median at −25 and +25 bp. The nine
  groups form a three-by-three grid. For each prior day, build groups
  before looking up its 09:36 to 15:50 returns. Clip training returns at
  their first and 99th percentiles, with at least 30 labels. Compare the
  pooled mean with a forecast for each cell that borrows information from
  neighboring cells. At 09:35 take the highest positive dollar score for
  entry at 09:36, or stay in cash.

The [group model](../signal_foundry/trading/policy_lab/opening_model.py)
solves `(diag(counts) + 12 I + 12 L) forecast = sums + 12 mean`. Here
`L` is the grid Laplacian. Each neighbor contributes a penalty for predicting
very different returns in adjacent cells. The pull toward the pooled mean
keeps the system solvable even with empty cells. The training step takes
O(n log n + 9³) time and O(n + 9²) extra space for at most 300 labels.

This comparison takes ideas from [opening range research](https://alexandria.unisg.ch/entities/publication/ab50f49b-4d5c-4aa8-aaa1-af7a4c131008)
and [stratified models](https://www.cambridge.org/core/books/abs/machine-learning-and-data-sciences-for-financial-markets/portfolio-construction-using-stratified-models/DC8E9E21CBC234B615B0D5E73A768CB3).
Our smaller stock list, one-share limit, delayed fills and nine groups make
this a separate experiment.

### Do the first-hour signals agree?

Set the version to `selection-technical-1`. At 10:30 each eligible stock
has 60 completed bars and a final close of \$90 or less. Entry uses the 10:31
open. Indicators restart at 09:30. Resolve ties in the original symbol order.

| Check | Test |
| --- | --- |
| Relative strength | Wilder RSI over 14 changes is above 50 and at most 70. An unchanged series scores 50. |
| Momentum | The 12-minute exponential average exceeds the 26-minute average. Their difference, MACD, is above its nine-minute signal average. |
| Price versus volume | The last close exceeds the volume-weighted mean of each bar's high, low and close averaged together. This approximates VWAP from bars. |
| Activity | First-hour volume at least matches its average across 10 or more complete first hours in the previous 14 sessions. A missing comparison fails the filter. |

Take the first eligible stock, the first to pass each individual test, or
the first to pass two of the three directional votes plus activity. Each
choice has its own book. A passing vote alone says nothing about the size of
the expected return.

Four other books use two forecasts trained on the same four resamples of
whole dates. The first model uses the final twenty minutes of prices, volume
and peer features. The second adds RSI, MACD, its histogram, distance from
VWAP, average true range, the first-hour return and the final ten minutes'
share of volume. Both learn the 10:31 to 15:50 move. Compare each model's
purchase, vetoing the first model's pick if it fails the vote, and ranking
only passing stocks on the average of both forecasts. The veto never buys
a substitute. All four require a positive score.

The [indicator code](../signal_foundry/trading/policy_lab/indicators.py)
uses simple-average seeds for smoothing. It scans a fixed 60-minute window
per stock. Computing the votes takes linear time and space in the input
bars. In the artificial example both boosted models earned \$2.54 after fees.
Combining the models with the vote left just \$0.17. Compare the underlying
trades before reading that gap as evidence about markets.

## Does checking every minute help?

Use `--pace` on the fixture generator. With a historical panel, use a
[price plan](policy-lab.md#what-the-worker-sees) with twenty prior sessions,
no news and the command `--policy-plan PLAN pace`. The timing study has its
own clock, methods, accounting and hindsight check.

### What the simulator knows

At 10:35 there are 65 completed bars from 09:30 through 10:34. An order
decided at 10:35 buys at the 10:36 open. Its scheduled sale uses the 10:41
or 10:51 open. The next possible decision comes **after** that sale.
The last decision at 15:34 can exit by 15:50. There are 300 possible decision
minutes before enforcing holding times, cash or trade limits.

A stock needs all 65 recent bars and a close no higher than \$90. A basic dip
rule takes the largest five-minute decline and holds for five minutes. One
version checks every 40 minutes starting at 10:35. Another checks every
minute. A third waits for a decline larger than the hurdle, a positive final
minute and a price below the previous hour's volume-weighted average.
Equal scores favor the earlier stock in the plan and then the shorter hold.

The seven learned rules choose the stock and exit time with the largest
positive score. Three variations check the phase model every 40 minutes,
restrict it to confirmed bounces, or use a forced ranking on the 40-minute
grid. The forced test compares price features with price plus phase on the
same clock. These two rankings buy even with negative scores if eligible
and funded. Along with cash, the three dip rules, seven threshold models,
two phase variants and two forced rankings give fifteen choices.

### What can be reinvested?

Both ledgers start with the same picks. **Settled cash** debits a purchase
and its fee immediately. Sale proceeds become available at the next session.
**Immediate reuse** credits proceeds after the sale. This second scenario
measures the value of faster access to funds. It gives no assurance that a
particular broker permits that behavior. Check the actual account and
[settlement rules](https://syndication.finra.org/content/frequent-intraday-trading-understanding-basics)
separately. Both simulations keep the one-share size.

* An unaffordable purchase increments the rejected counter. The simulator
  checks affordability before reading later prices. It skips a signal while
  invested. The limit of 45 round trips applies to the **whole block**. A busy
  first day can use the entire budget and leave the next four days in cash.
* Both prices must be at most \$100. Keep every low while holding, plus the
  sale open. For the loss check take the worse of the final net and the low
  minus the purchase outlay. Include losses already incurred that day or in
  the block, whichever is greater. Gains cannot hide a \$25 loss on a single
  trade. At a loss of \$25 or more, stop and mark the book incomplete. This
  test cannot guarantee a sale at the limit.
* A missing price path or an out-of-limit fill also stops the book. When
  the sale both exceeds \$100 and crosses the loss limit on the way there,
  the ledger reports `exit_limit` first. Neither violation earns a return.
  A rejected purchase with insufficient cash has no position to close.

### What can a frequency tell us?

A price can move up and down every few minutes and still end near where
it started. Power measures how much variation falls in each frequency
band. It loses the position in the cycle. Phase adds information about that
position. Only future, held-out returns tell us whether either helps.

The [feature builder](../signal_foundry/trading/pace/features.py) uses
20-minute peer features, the seven indicators over the trailing hour,
returns and volatility over 16, 32 and 64 minutes, and the time of day.
Each of the other six views adds information from the **same** completed
bars. Nothing crosses the opening bell.

| Input | Extra information |
| --- | --- |
| Price features | Time-domain baseline described above |
| FFT power | A 64-minute spectrum and the change in the summary between the first and last 32 minutes |
| Power and phase | The previous row plus real and imaginary components for periods of 4, 8, 16 and 32 minutes, normalized by the nonzero-frequency norm |
| STFT at 16, 32 or 64 minutes | Three separate models. Each moves one trailing window forward one bar at a time. |
| All three windows | The three short-time Fourier summaries ending on the same bar, without the phase or change columns |

Start with 64 adjacent one-minute log returns in bp. For each width, remove
its mean, apply a symmetric Hann window and compute a real FFT. Drop the
zero-frequency coefficient, double interior power and count the Nyquist bin
once. Split the power shares at 1/16, 1/8 and 1/4 cycles per minute. An exact
boundary belongs to the higher band. Empty bands contribute zero. Append
normalized entropy and the logarithm of one plus total power. A flat window
contributes zeros. The short window reacts quickly but cannot resolve a
32-minute period. The long one distinguishes closer frequencies but retains
older observations.

Run `uv run --locked python -m foundry_build.pace_crosscheck` from the root
for the [Signalattice comparison](../foundry_build/pace_crosscheck.py).
The largest absolute magnitude difference here was below 9 × 10⁻¹⁵. Test a flat series, known cycles and future price
changes before interpreting the plots. The FFT work per observed stock
minute is O(Σ w log w) for fixed widths w. The worker holds a bounded
panel of at most 25 × 15 × 390 bars and processes one model design at a time.

### How we test the forecast

Refit on the previous twenty sessions before scoring each test day. Training
uses one in every five decision minutes with an offset of 17 plus the
training date's ordinal, modulo five. Stack the two holding times as a
feature. Remove training rows with missing endpoints. Require at least
32 observed labels for **each** horizon. Per fit there are at most 36,000
training rows and 9,000 test rows. A future gap can remove a test label
without changing the forecast.

Use four matched draws of whole training dates. Each draw learns its own
1st and 99th percentile cutoffs, medians and interquartile scales, and clips
training targets. Predictions are averaged. Score the original, unclipped
outcomes. Compare mean absolute error with predicting zero change and check
the average within-minute rank correlation where ranks vary. An error
reduction in bp can coexist with no trades. Check the threshold and the
forced rankings separately. Overlapping returns share prices.

The [timing summary](../foundry_build/pace_reference.py) compares four
pairs of block means in daily dollars. They cover fast versus slow dips,
phase versus price, phase versus power, and immediate versus settled
proceeds for fast dips. The three STFT widths and their combination form a
second exploratory family against price alone. Use the [paired procedure](policy-lab.md#audit-a-run)
with at least six complete blocks for inference. The nominal 95% block
intervals and the four-way adjustment for each family answer different
questions. Training windows overlap and the tests do not adjust for every
strategy a researcher might try. See the [study of technical rule selection
and costs](https://doi.org/10.1016/j.jfineco.2012.06.001)
for why this matters.

### Could perfect timing have reached the goal?

Suppose an observer knows the entire day in advance. Could even that
observer earn \$10, or 2% of the initial \$500? We ask this question
**after** recording the trades. A shortfall rules out that target on the
observed prices under the stated rules. A gain says nothing about whether a
trader could have spotted the opportunity in time.

In the five-day artificial example the best day earned \$2.42 after costs
at the tested exits. Removing the costs raised the best day to \$4.23.
Allowing any pair of opens with costs produced a different peak of \$4.33.
Compare the first two columns to isolate costs. Compare the first and third
to isolate the rules for entry and exit.

![Synthetic prices. With 45 trips shared over five days, the daily limits averaged 1.60 USD with the tested exits and 3.33 USD with any two opens.](evidence/workstation/hindsight.png)

Both [calculations](../signal_foundry/trading/pace/ceiling.py) let the
observer pick any eligible stock, skip losses, reuse proceeds and ignore the
loss stop. Both cap each fill at \$100, trade one share at a time and charge
0.10% per side unless stated otherwise. We include days with missing bars
in the observed results and give a separate target count for complete days.
Gaps leave the full day's opportunity unknown.

**Tested exits.** We keep the 65-bar history, \$90 prior close limit and
10:35 to 15:34 ET decision window. A decision at minute t buys at t + 1
and sells 5 or 15 minutes later. We require both opens and every low while
holding. If the sale is at 10:41, the earliest next decision is 10:42 and
the next possible purchase is 10:43. We let the observer choose the better
exit and stock, even if no model wanted that trade.

For each minute t and holding period h, keep the largest net gain G(t,h)
among eligible stocks. A missing or losing opportunity contributes zero.
Let V(t,k) be the most we can earn from t onward with at most k trips left.
With no trips or no remaining decision minutes it is zero. Work backward.

```text
skip = V(t + 1, k)
take(h) = G(t,h) + V(t + h + 2, k - 1)
V(t,k) = max(skip, take(5), take(15))
```

Advancing beyond the sale prevents overlap. The shortest trip separates
decisions by seven minutes, so even the fastest schedule allows at most 43
trips in the 300 decision minutes. We repeat the calculation with zero
costs to isolate the effect of trading costs. With H horizons, T minutes,
S stocks and K trips, the work is O(H T (S + K)). Prefix counts of missing
bars keep the space bound at O(T (S + H + K)).

**Any two opens.** Now the observer can start before 10:35, ignore the
history requirement and choose any later observed sale open that day. The
table and bars use this wider choice. Each peak can come from a different
session. Let F(k,t) be the best profit after at most k completed trips through
minute t, flat at the end. Set F(0,t) and F(k,−1) to zero. At minute t
either keep the previous best or sell stock s bought at an earlier open u.

```text
entry(s,k,t) = max over u < t of [ F(k−1,u−1) − 1.001 × open(s,u) ]
F(k,t)       = max of F(k,t−1) and all [ entry(s,k,t) + 0.999 × open(s,t) ]
```

Keep the best entry separately for each stock. An entry can use only profit
available **before** its minute. A sale can use only an earlier entry for
that same stock. These two constraints prevent both same-minute reuse and
selling a different stock. Carrying forward the maxima gives O(S T K) time
and O(S T + K) space for S stocks, T minutes and cap K ≥ 1. The implementation
uses integer price units. A second pass allocates at most K trips across D
sessions in O(D K²) time. It prevents spending the entire block's allowance
again every day. We apply that shared cap separately to each calculation.
The browser and the server check both budgets and verify that even a
portfolio's winning trades alone fit the tested schedule's bound. None of
these calculations can choose a trade in the simulator.

Timing reports use `pace-2`. Each session keeps the broad `opportunities`
curve, the stricter `scheduled` curve and its zero-cost peak,
`frictionless`. The block reports both `envelope` and `scheduled_envelope`.
The summary puts the new numbers under `observed.scheduled`. To inspect a
`pace-1` archive, use its original checkout and worker. To compare the two
clocks, rerun the original inputs in a fresh directory. Keep the old archive
and verify the decisions and ledgers against it. Changing a version label
cannot recover the new measurements.

## Keep a longer study private

Use `--window LABEL REPORT...` once per period in chronological order.
Historical labels are `development`, `reserved`, `supplement`, `opening` and
`technical`. Fixtures use `example`. Keep the event availability, design and
block length consistent within a window. The stock archive admits at most
eight windows of up to 24 blocks, 96 total. Supply timing reports directly
to `pace_reference` in date order, at most twelve equal-length blocks. The
command prints the archive path and writes a sibling JSON summary.

Use the same symbol order, worker, build, source and backend throughout each
archive. Test dates must be unique and ordered. Include the corresponding
startup plan. A changed file, a mixed build, repeated plans or a missing
startup panel will stop loading. Both readers require an owner-only parent
directory, a SHA-256 filename and an archive of at most 4 MiB. Keep every
report and the raw source receipts. A content hash detects changes under
the recorded name. It cannot prove who produced the results.

For a local capacity check, two concurrent CLI workers on an Apple M4
replayed eight five-day timing panels in 112 seconds. Each had 15 stocks
and twenty earlier dates. The per-panel wall times including startup were
26.7 to 29.2 seconds, median 28.1 seconds. Peak reported child memory was
about 624 MiB for one process. This run used the versions above, one thread
per numerical library and already available files. The browser admits one
comparison at a time. Missing quotes, spreads, available size, taxes, impact
and partial fills can all change the outcome. A current-vintage stock list
can exclude firms that disappeared. Keep these studies separate from
[paper operations](paper-operations.md) and capital decisions.
