# Which models earned enough to cover their costs?

**The trade size set a hard limit on the daily goal.** Five percent of a
fresh \$500 account is \$25. We gave a hypothetical trader every future
price on the same five-minute schedule. Across 19 stocks and four dates
the best single stock-day earned \$2.20 after costs, or \$3.49 with free
trades. No forecasting algorithm could reach \$25 under those rules on
these dates.

The most interesting result was the gap between prediction and trading.
On ten new stocks, giving Q-learning information from two other symbols
raised gross profit by \$1.03. It added 14 trades and \$1.33 in costs.
The simpler version kept more money. Both versions lost money on the
earlier nine stocks. These numbers come from historical simulations.
They give us no basis for committing capital.

[Open Recorded results](http://127.0.0.1:8765/nexus#results) on a local
[workstation](operator-workstation.md). Try moving the fee from 10 to
20 basis points. The [minute evidence](evidence/workstation/rolling.json)
and [daily evidence](evidence/workstation/boosted.json) include losing
models and models that stayed out of the market. One basis point (bp)
is 0.01%.

## Did a more accurate forecast earn more money?

![Forecast errors on ten new stocks and the price of changing positions](evidence/workstation/rolling.png)

Each symbol started in its own simulated account. The ten new accounts
started with \$5,000 in total. We could buy one share, trade no more than
100 orders over the test, spend up to \$100 per order and hold no position
overnight. The loss limit was \$25. The simulator charges 10 bp on each
side. Cash earns zero. A count of trades below means completed round trips.

| Rule on ten new stocks | Trades | Wins | Gross USD | Costs USD | Net USD | Net at double cost | Worst drawdown USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning, stock only | 17 | 9 | 2.5824 | 1.3201 | 1.2623 | −0.0578 | −1.5668 |
| Q-learning, with peers | 31 | 11 | 3.6155 | 2.6472 | 0.9683 | −1.6790 | −1.7815 |
| XGBoost, stock only | 3 | 1 | 0.4019 | 0.3432 | 0.0587 | −0.2845 | −0.2353 |
| Neural network, with peers | 2 | 0 | 0.1169 | 0.2298 | −0.1129 | −0.3427 | −0.1563 |
| Momentum | 155 | 15 | −0.7017 | 13.1636 | −13.8653 | −27.0289 | −13.8653 |

Only six of ten stocks traded under either Q policy. Stock-only Q-learning
gained **0.0252% in total** on the \$5,000 and spent 3,620 stock-minutes
invested. The peer version spent 3,505. Their break-even costs were 19.56
and 13.66 bp per side. Repricing holds the fills fixed. A policy retrained
at another fee could trade differently. CatBoost and histogram boosting
never traded in either variant. Peer XGBoost and the stock-only network
also sat out. A zero from staying in cash says little about forecast skill.

| Net USD by stock group | Dec 21 | Dec 22 | Dec 23 | Dec 24 | All four days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock only, ten new names | +0.778 | +0.138 | +1.171 | −0.825 | +1.262 |
| With peers, ten new names | +0.968 | +0.617 | +0.596 | −1.212 | +0.968 |
| Stock only, nine earlier names | +0.338 | −0.411 | −0.390 | +0.040 | −0.424 |
| With peers, nine earlier names | +0.165 | −1.472 | −0.197 | +0.117 | −1.387 |

The six new industry stocks contributed \$1.92 of stock-only Q profit.
Only two traded. The four bank and airline stocks lost \$0.66. These
groups share four dates. Treating 2,480 correlated market
observations as independent trials would give a misleading sense of
certainty. This is an exploratory comparison with no fresh time period.

### How much could perfect timing have earned?

We added this diagnostic after looking at the results. At each eligible
open, keep the best cash balance achievable while flat and the best cash
balance while holding one share. Start flat at zero profit. If the share
price is within the order cap, compute both updates from the previous pair.

```text
next_flat = max(flat, holding + price × (1 − fee))
next_holding = max(holding, flat − price × (1 + fee))
```

If the price exceeds the cap, keep both balances. Start the holding state
at negative infinity because there is no free share. Return the final flat
balance. These two states cover waiting, buying and selling. Once inventory
is the same, a path with less cash cannot improve a future sale. The scan
takes linear time and constant extra space. It relaxes the order-count,
loss and maximum-hold limits, so it gives an upper bound. It never supplies
a feature or target to a model. The test suite compares the scan with every
legal buy/sell sequence on 1,024 short paths at three fee levels.

We reset the account to \$500 for each bound. The actual replay counts a
5% day against that morning's equity. We checked all 15 strategy rows on
each name. None reached 5%. The result says nothing about short sales,
other execution schedules or future opportunities. Scaling exposure would
also change the risk and costs.

## Which research ideas held up?

[Huddleston, Liu and Stentoft](https://doi.org/10.1093/jjfinec/nbab007)
found that lagged constituent returns helped forecast five-minute market
returns. Their ensemble results included transaction costs. We had only
two peers per target and forecast individual names. We tested whether
peer information improved otherwise matched models.

[Krauss, Do and Huck](https://doi.org/10.1016/j.ejor.2016.10.031)
compared deep networks, boosted trees, forests and ensembles on daily
S&P 500 relative returns. Their headline ensemble gain preceded costs.
We tested nonlinear learners and a separate equal-weight ensemble.
The target horizon, universe and trade sizes differ from their study.

[Novy-Marx and Velikov](https://doi.org/10.1093/rfs/hhv063) examined
turnover and the benefit of requiring a stronger signal to enter than
to hold. We tested that distinction with a 30-minute forecast. A single
peer-assisted entry gained \$0.1574 with the looser exit and lost \$0.0129
with the stricter exit. On the stock-only forecasts, loosening the exit
worsened net results from −\$0.1461 to −\$0.2843 across three trades.
Four entries cannot establish which exit policy to use.

### Forecasts on the ten new stocks

Mean absolute error measures the average absolute distance between a
forecast and the realized return, in basis points. Lower is better.
Predicting zero means the next price equals the entry price. We include
every forecast, including those on stocks too expensive to trade.

| Horizon and model | Training error, stock only / peers | Later error, stock only | Later error, with peers |
| --- | ---: | ---: | ---: |
| 5 minutes, no change |  | 9.72 | 9.72 |
| CatBoost | 9.68 / 9.64 | 9.85 | 9.84 |
| Histogram boosting | 8.88 / 8.40 | 10.23 | 10.20 |
| Neural network | 10.01 / 15.23 | 10.24 | 15.03 |
| XGBoost | 7.56 / 7.17 | 10.47 | 10.42 |
| 30 minutes, no change |  | 22.31 | 22.31 |
| Ridge |  | 23.08 | 24.90 |
| Random forest |  | 23.75 | 24.26 |
| Histogram boosting |  | 24.18 | 24.08 |
| Equal-weight ensemble | 27.07 / 23.39 | 23.36 | 23.48 |

Training errors average the fit diagnostics over refits. The 30-minute
worker retains training error for the ensemble only. The stock-only
neural loss fell from 0.651 to 0.411 and the peer loss from 1.226 to
0.825 on average. The largest final Q updates were 0.72 and 0.73 bp.
The fixed budgets do not establish convergence. The lower in-sample
XGBoost error did not carry over to later forecasts.

### Did the support and resistance lines help?

Support vector regression (SVR) estimates an exit price relative to the
last known close. We fit an RBF kernel with C = 10 and epsilon = 1 on
the earlier training rows. The last 48 completed windows calibrate the
lower and upper distances using the 10th and 90th percentiles of low and
high residuals. Count a breach if any low or high during the next five
minutes crosses its boundary. Count a window that crosses both only once.

| Range | Mean width | Breached windows | Rate |
| --- | ---: | ---: | ---: |
| Prior 20 minutes | 42.52 bp | 1,221 / 2,480 | 49.23% |
| SVR | 47.33 bp | 596 / 2,480 | 24.03% |
| Same SVR width centered at the last known close | 47.33 bp | 548 / 2,480 | 22.10% |

We added the last row after seeing the first two. The simpler center
produced 48 fewer breaches. Some apparent improvement came from width,
and we have no reason to treat the SVR center as a buy or sell signal.

## Daily test on a longer history

We ran 12 jobs on nine eligible stocks using two portfolio rules. We froze
the [comparison before fitting the new trees](https://github.com/srgangaram-swe/SignalFoundry/issues/29).
The dates had already been examined in the [original study](return-study.md).
These are cumulative returns over 1,057 sessions from January 9, 2014 to
March 22, 2018. They span more than four years.

![Net returns for both portfolio rules and uncertainty about each difference from Ridge](evidence/workstation/boosted.png)

| Learner or control | Long only | Drawdown | Long/short | Drawdown |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 42.07% | −15.94% | −4.29% | −7.87% |
| XGBoost | 34.45% | −13.17% | 3.95% | −5.48% |
| CatBoost | 17.95% | −17.76% | −13.49% | −15.38% |
| Histogram boosting | 9.03% | −16.91% | −12.06% | −14.49% |
| Extra Trees | 39.19% | −15.39% | −15.32% | −18.89% |
| Random forest | 5.13% | −17.64% | −17.11% | −18.03% |
| Historical mean | 35.51% | −15.69% | −19.25% | −19.49% |
| Momentum | 19.34% | −19.05% | −15.94% | −16.88% |

XGBoost was the only profitable long/short run. Its average daily advantage
over Ridge was 0.79 bp. The adjusted interval ran from −2.08 to +3.76 bp,
which includes zero. The equal-weight buy-and-hold basket gained **52.68%**
with a 17.11% drawdown. Its market exposure differed from the models'.
The best model-day gained 3.71%. Holding gained up to 4.02% in a day.

For each pair we resampled matched daily return differences 10,000 times
in circular blocks of 20 sessions. We used a Bonferroni adjustment across
30 comparisons, targeting 95% family coverage. The family includes all
eight rows against holding and the seven non-Ridge rows against Ridge in
both portfolios. The intervals depend on the block choice. The adjustment
does not cover hypotheses considered earlier or repair selection bias.

We used the cached Signalattice WIKI export (13,169 rows, 2013 through
March 2018). AAPL served as the excluded benchmark. We used 17 expanding
folds, 252 initial training days, a five-session embargo, a one-session
forecast, five-session rebalancing and the next open for execution.
Seed 42 applies throughout. Forests used 24 trees. Boosters used 48 rounds,
depth four and learning rate 0.05. The [daily protocol](return-study.md)
details costs, limits and controls. The current-vintage history lacks a
complete record of delistings, universe changes, corporate actions and
revisions. These stale prices cannot establish present liquidity or borrow.

## How we constructed the rolling test

We fixed the [rolling design](https://github.com/srgangaram-swe/SignalFoundry/issues/30)
and [additional comparisons](https://github.com/srgangaram-swe/SignalFoundry/issues/31)
before scoring the respective new samples. The free
[FirstRate Data histories](https://firstratedata.com/free-intraday-data)
contain split-adjusted one-minute bars. Each usable instrument had 3,720
aligned regular minutes over ten sessions, December 11–24, 2026. The first
six dates gave us initial history. December 21–24 supplied the 1,380 test
minutes per instrument, with a short final day. We kept every complete
group, even when the price cap prevented trades.

| Group | Input files in order | Targets | Disposition |
| --- | --- | ---: | --- |
| Earlier | BAC/F/T, CCL/PFE/VZ, AAPL/MSFT/SPY | 9 | Development |
| Original industry plan | HBAN/KEY/RF, AAL/DAL/LUV, BKR/HAL/SLB | 0 | RF lacked three bars and LUV lacked five. BKR and HAL were absent from the free catalog. The BKR file returned HTTP 404. |
| Separate extension with market control | HBAN/KEY/SPY, AAL/DAL/SPY | 4 | SPY used as input only |
| Separate industry extension | JPM/C/WFC | 0 | C lacked two bars |
| Separate industry extension | AMD/NVDA/INTC, XOM/CVX/OXY | 6 | Complete |

The original industry comparison failed the availability check. We
recorded the extension separately before fitting it. We neither filled
gaps nor removed days. The ten new stocks combine the four market-control
and six industry stocks. They use the same dates as the first nine.

### What a model knows at 9:51 a.m. Eastern

The first decision uses 20 completed bars from 9:30 through 9:49. We
leave the 9:50 minute for processing and simulate a fill at the 9:51 open.
The five-minute target is the percentage move to the 9:56 open, expressed
in bp. Subsequent decisions come every five minutes. Positions close at
least ten minutes before the bell. Refits start at 9:51, 11:51 and 13:51
on normal days. A label ending at the fit time is still excluded. A later
fit can use an earlier test outcome once the exit has passed.

The [grid](../signal_foundry/trading/rolling/grid.py) keeps up to 216
settled examples for five minutes and 432 for 30 minutes. Every fit needs
at least 96. Scaling uses its training rows alone. Each instrument has
11 refits per horizon, 248 five-minute decisions and 228 overlapping
30-minute forecasts. Overlaps and shared dates limit statistical inference.

- **Stock only.** Inputs include returns over 1, 5, 10 and 15 minutes,
  the gap to the 20-minute mean, volatility, range, relative volume and
  time since the open.
- **With peers.** Use up to 120 synchronized, non-overlapping five-minute
  close returns, excluding overnight jumps. Compute sample covariances
  (bp squared) and correlations. A constant series contributes zero
  correlation. For the projection, shrink covariance 10% toward its
  diagonal, add 10⁻⁸ to the two peer diagonal entries and solve for the
  weights. The latest peer moves, covariances, correlations, projected
  common move and residual supplement the original features. The weights
  describe co-movement. They do not assign portfolio positions.
- **Five-minute decisions.** The regression threshold covers both charges
  plus a 10 bp margin, about 30.02 bp. We compare 48-round tree fits
  with a neural network using 16, 8 and 4 hidden units, ReLU and 32 Adam
  epochs. The momentum rule uses a 10 bp gap above the recent mean.
  [Tabular Q-learning](../signal_foundry/trading/rolling/policy.py)
  groups trend, gap and optional common movement into three bins each.
  It tracks inventory, charges for switching, discounts future rewards
  by 0.9 and runs 16 sweeps. It prices a compulsory exit on the last step.
  Ties and unseen states choose cash. The reward assumes a price-taking
  share. The execution ledger enforces separate limits.
- **Thirty-minute decisions.** Average Ridge (penalty 10), a depth-four
  48-tree random forest and 48 histogram boosting rounds with equal
  weights. Recheck the entry hurdle every five minutes, or keep an existing
  position while the forecast remains positive. Each position expires
  after 30 minutes. An expiry and a new entry cannot share a timestamp.

Execution at a historical open is an assumption. The flat charge cannot
recover actual bid/ask quotes, impact, queue priority, latency, partial
fills or taxes. No simultaneous portfolio allocation, operating account
or live adaptation is involved. A credible follow-up needs later dates
kept away from model selection, point-in-time histories, quote-level costs
and separate broker reconciliation. See the [capital review](operator-workstation.md#check-readiness).

## Reproduce the comparisons

Start from the [checkout guide](../README.md#verify-a-checkout). The
following optional worker installation uses the AlphaForge lock. This
comparison does not use LightGBM. We leave it out of the research worker
while [dependency review](https://github.com/srgangaram-swe/SignalFoundry/issues/23)
remains open. Locked audit jobs still check the full dependency set.

```sh
set -eu
umask 077
uv sync --project packages/alphaforge --locked --extra dev --extra data \
  --extra ml --no-install-package lightgbm
packages/alphaforge/.venv/bin/python -I -c 'import xgboost, catboost'
uv run python -m foundry_build.challenger_plots var/paired-figures
```

That last command needs only the public summaries and a fresh destination.
For a daily rerun, point `BUNDLES` at a private directory containing the
validated bundle identified by `source` in the daily JSON. With one writer
per fresh state directory, run the following in a POSIX shell.

```sh
set -eu
umask 077
: "${BUNDLES:?Set BUNDLES to the approved parent directory}"
mkdir var/paired-daily
uv run python -m foundry_build.boosted_reference var/paired-daily/inputs --requests
for style in long_only_topk long_short
do
  for job in var/paired-daily/inputs/"$style"-*.json
  do
    key=$(basename "$job" .json)
    uv run signal-foundry --bundles "$BUNDLES" --state "var/paired-daily/$style" \
      run "$job" --key "paired-$key" > "var/paired-daily/$key.report"
  done
done
uv run python -m foundry_build.boosted_reference var/paired-daily \
  > var/paired-daily/summary.json
```

For minute data, [freeze one local plan per triple](intraday.md#run-on-your-own-data)
and follow the [provider license](https://firstratedata.com/about/license).
Use the directory names and symbol order from
[GROUPS](../foundry_build/rolling_reference.py). Use a new directory under
`var`. Each plan goes in `var/profiles/GROUP/study.json` with the three
CSV files. The study hashes in the published evidence identify the exact
profiles. Later sample downloads can differ. Never substitute another
calendar and call it a reproduction.

```sh
set -eu
umask 077
mkdir var/paired-reports
for name in active transfer original bankpair airpair chips producers
do
  file="var/profiles/$name/study.json"
  state="var/paired-reports/$name"
  uv run signal-foundry --state "$state" --minute-study "$file" study \
    > "var/paired-reports/$name-study.json"
  for ticker in $(jq -r '.symbols[]' "$file")
  do
    if [ "$ticker" = SPY ] && [ "$name" != original ]
    then
      continue
    fi
    uv run signal-foundry --state "$state" --minute-study "$file" \
      rolling --symbol "$ticker" > "var/paired-reports/$ticker.json"
  done
done
uv run python -m foundry_build.rolling_reference var/profiles var/paired-reports \
  > var/paired-reports/summary.json
```

The second loop requires jq. The saved reports contain private observations.
Only reviewed aggregates and images derived from those aggregates belong
in the repository. The exporter recomputes the 3 × 3 matrices, future
ranges and prior ranges from the original bars. It checks dates, software,
exposure, fees and daily totals before combining symbols. The receiving
service independently marks the cash ledger and verifies forecast labels.
A stale digest, gap, malformed report or mismatched build blocks a result.

### Limits, checks and recovery

On an Apple M4 using Python 3.13, NumPy 2.5.1, scikit-learn 1.9.0,
XGBoost 3.3.0 and CatBoost 1.2.10, 19 serial CLI invocations with the
inputs above took 3.95 to 4.10 seconds each. The median was 4.03 seconds
and p95 was 4.09 seconds. We used `/usr/bin/time -l` on each command,
including process startup, without a warmup. Reported peak resident memory
ranged from 259 to 268 MiB. These are local observations. The isolated
worker has a 120-second CPU limit, a 150-second runner timeout and a
4 MiB result limit. A browser request can time out earlier. Concurrent
report requests share one nonblocking slot.

Tests perturb the first unknown price, remove a peer bar, change an
artifact, inject invalid projections and alter the settlement ledger.
The CLI and HTTP paths use the same worker. Browser tests exercise both
themes, keyboard navigation, mobile layout, playback and repricing.

To roll back, stop the affected local instance, retain its private state
and reopen the previous build with its matching files. Changing the
profile, package environment or source can invalidate comparisons. Use
a fresh store for new work. No study writes a broker credential, selects
an account, changes the capital review or sends an order.
