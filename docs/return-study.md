# Did any model earn 5% in one trading day?

**No.** We counted a day only if the gain after modeled costs reached 5%
of that morning's simulated equity. Cash left idle counts in the denominator.
The best daily model result was 3.71%. In the separate intraday study the
best model-day was 0.0303%. These are historical simulations. We used
no credentials, broker orders or real capital.

This page covers the original schedules and fixed intraday rules. The
[follow-up study](paired-research.md) tests boosted trees, rolling fits,
peer effects and a learned trading policy on additional names. It reports
those samples separately.

## How to read the two goals

Suppose a simulated account starts with \$500 and earns \$10 after costs.
Day one cleared 2%. Day two starts with \$510, so the two goals now take
\$10.20 and \$25.50. The example earns exactly \$25.50 that day, loses
\$11 the next day and stays in cash on day four. Two of four days
reached 2%. Only one reached 5%.

![Synthetic four-day example. The net gain falls from \$24.50 to a \$1 loss without day two.](evidence/workstation/session-check.png)

The two checks ask different questions. The original four days cost \$1.75.
Paying twice that brings the gain down to \$22.75. Keeping the original
costs and dropping day two turns the gain into a \$1 loss. These are
calculations on a [fixed example](evidence/workstation/session-check.json).
No strategy produced these numbers. The earlier historical study below
retains the 5% threshold it used when we ran it.

The [plot generator](../foundry_build/session_plot.py) and the browser
component test share those four observations. From the repository root,
use a fresh output path with the locked development environment.

```bash
out="$(mktemp -d)"
uv run python -m foundry_build.session_plot "$out/session-check.png"
uv run pytest tests/test_session_plot.py tests/test_daily_leaderboard.py
npm --prefix apps/nexus run test -- tests/performance.test.tsx
```

## Was a daily model better than holding the stocks?

A long-only Ridge run finished 42.07% above its starting value. Buying the
nine eligible stocks in equal weights and holding them over the same dates
finished 52.68% ahead. The difference was 10.61 percentage points in favor
of holding. Ridge lost 15.94% from peak to trough. The passive loss from
peak to trough was 17.11%. The two strategies carried different exposures.

![All 16 results alongside two calendar-matched controls, with daily ranges](evidence/workstation/daily.png)

| Ridge strategy | Rebalance every | Sessions | Net over period | Worst drawdown | Best day | Worst day | Matched hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long/short | 5 sessions | 1,057 | −4.29% | −7.87% | 1.31% | −0.94% | 52.68% |
| Long only | 5 sessions | 1,057 | 42.07% | −15.94% | 3.71% | −3.58% | 52.68% |
| Long/short | 20 sessions | 1,042 | −5.08% | −10.94% | 1.42% | −2.01% | 54.93% |
| Long only | 20 sessions | 1,042 | 31.36% | −19.79% | 3.15% | −3.88% | 54.93% |

We started with the local Signalattice WIKI export. It contains 13,169
daily observations on ten stocks from January 2013 through March 2018.
AlphaForge adjusts opens, highs and lows with the ratio of adjusted close
to close. We excluded AAPL as the benchmark. The study uses a fixed,
current-vintage sample. It lacks complete membership, revision, delisting
and corporate-action histories. Survivorship and selection can affect all
these results.

We used seed 42, technical features without the hidden Markov model,
17 expanding folds, at least 252 training days, a five-session embargo,
a one-session horizon and test windows up to 63 sessions. Preprocessing
fits within training folds. The first evaluation date was January 9, 2014.
The simulator reserves time to exit. Five-session runs end March 22, 2018
and twenty-session runs end March 1. Compare runs inside a group.

The ledger started with one million simulated accounting units, independent
of our intraday study. A decision at the close could first trade at the
following open. The model charged 1 basis point commission, 2.5 half spread
and 2 slippage per side. Annual assumptions were 1,000 basis points of
short borrow and 500 of financing. Model settings retained the 20% name
cap, 100% gross ceiling, 5% participation cap, turnover control and drawdown
response. The unranked passive basket used the same execution engine with a
single initial allocation and a matching exit. It did not rebalance or apply
the model's target controls. Cash earned zero.

The original long/short comparison included linear regression, Ridge, Lasso,
Huber, a random forest and two baselines. The default 200-tree attempt
failed in the bounded worker. The successful run explicitly used 24 trees.
We kept the failed attempt locally. Ridge led this group despite losing
money. We then [specified three additional Ridge comparisons](https://github.com/srgangaram-swe/SignalFoundry/issues/27#issuecomment-8168950489)
on the same history. The long-only version selected up to five highest-ranked
names. Both historical-mean and momentum baselines ran in every cell. All
eight completed jobs reproduced their model scores when we added the
passive control. A rising market can reward being long even with weak
forecasts. None of these runs establishes an advantage on a new period.

[Daily results](evidence/workstation/daily.json) include all sixteen comparisons,
daily volatility, the fifth percentile, exposure, turnover, modeled cost
impact and a matched uncertainty check. Fractional returns use 1.0 for 100%.
For each model we subtracted the passive daily return from its own daily
return and resampled the paired differences in circular blocks of 20 dates.
Each of 10,000 draws used the original number of sessions. We used seed 42
and Bonferroni-adjusted percentile limits for sixteen comparisons at a 5%
family error level. The three entries in vs_hold_bps give the lower limit,
observed average and upper limit in basis points per day. For the five-session
long-only Ridge comparison they were −3.12, −0.73 and 1.55. Every interval
included zero. The intervals assume stable local dependence and cover only
the listed comparisons. They cannot undo prior model selection, repair the
universe or show what would happen today.

## What changed when we traded less?

On the original rules, modeled charges consumed $29.07 across 485 trades.
Before charges, those trades made just $0.15. The two more selective rules
cut costs to $1.69 across 38 trades. The gross result also fell slightly.
Most of the apparent improvement came from avoiding trades.

![Net returns, idle rules and a perfect-foresight ceiling for six affordable stocks](evidence/workstation/returns.png)

| Rules and sample | Round trips | Gross USD | Costs USD | Net USD | Net at double cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, BAC F T | 259 | 0.12 | 13.63 | −13.52 | −27.15 |
| Selective, BAC F T | 21 | 0.07 | 0.64 | −0.57 | −1.21 |
| Original, CCL PFE VZ | 226 | 0.03 | 15.43 | −15.40 | −30.84 |
| Selective, CCL PFE VZ | 17 | −0.11 | 1.05 | −1.16 | −2.20 |

Each row sums six independent experiments, two rules for three symbols.
Each starts separately with $500. A row is useful for auditing expenses.
It does not describe an account with shared capital. The stress calculation
doubles costs on identical trades. Actual fills and decisions could change
under higher costs.

We used 33,480 regular-session minutes from nine [FirstRate Data samples](https://firstratedata.com/free-intraday-data).
The first six dates, December 11 and 14–18, 2026, supplied the training history.
The four later dates, December 21–24, supplied 1,380 test minutes per stock.
December 24 closed at 1 p.m. New York time. We retained every session, including
days in cash. The [three additional stocks](https://github.com/srgangaram-swe/SignalFoundry/issues/27)
were specified before their files were retrieved. They share the same dates.
We had seen the earlier runs on the original dates before proposing the
changes. Both comparisons are exploratory.

- Each experiment could hold one share long or stay flat. Orders were capped
  at $100 with 100 order slots per experiment including exits. The loss
  limit was $25. We charged ten basis points on each purchase and sale.
  AAPL, MSFT and SPY exceeded the order cap. We left them in the evidence.
- The signal compares the last completed close with a twenty-minute average.
  We left one complete processing minute before execution at an open. The
  original rules require a deviation above ten basis points in their chosen
  direction. Ridge used a five-minute forecast and a cost-adjusted hurdle.
  It stayed flat for all nine symbols.
- The two alternatives require the largest of the original cutoff, three
  one-way costs and the prior 90th percentile of absolute deviations rounded
  up to a whole basis point. We used three initial sessions and checked the
  next three sequentially before freezing the threshold. F and CCL used
  33 basis points and the others used 30. After entry we held to a crossing
  back through the mean or the closing buffer. Every position had to close
  at least ten minutes before the end of the session.
- We compared cash with a passive one-share reference that buys at the
  first eligible open and sells at the closing buffer each day. That
  reference ignores the order cap. For the six affordable stocks the
  selective rules traded on 21 of 48 stock-rule-days. Two days made money.
  Cash matched the idle rules and beat every active full-period result.

For a one-share long position, even a trader with perfect foresight could
earn at most the sum of all positive changes between consecutive minute
opens. This assumes free instantaneous trading, skips every decline and
ignores all order limits. The largest such bound on the six affordable
stocks was $3.9351. A first-day 5% gain would require $25. Even the relaxed
bound was below the target on every one of those dates. This observation
applies only to the sampled grid, size and starting equity. Increasing
position size to force a target would change the risk question.

## Reproduce the checks

Use the [workstation setup](operator-workstation.md). Keep inputs, stores
and individual price paths private. Source files may roll forward. Verify
the exact hashes first. If the files differ, report a new study. See
[the data license](https://firstratedata.com/about/license).

1. For the daily check use the WIKI bundle digest in [daily.json](evidence/workstation/daily.json).
   In a fresh private state run the five original models once, with the
   named 24-tree override, and the three Ridge variants. Use the defaults
   described above. Each request must use the same approved bundle and
   benchmark. Stop the server before examining the saved store.
2. For minute replay create directories named original, active and transfer.
   Use the [minute plan format](intraday.md#run-on-your-own-data) and the
   three symbol groups in [returns.json](evidence/workstation/returns.json)
   in order. Use split-adjusted inputs, New York regular sessions and the
   split above. Run study once per group with an isolated state. Save
   the output from backtest for each symbol as SYMBOL.json beside its CSV.
3. Run the checks from the repository root. Use an unused output directory.
   The plotting commands render the reviewed aggregates, so compare the
   recomputed evidence before generating the figures.

```sh
umask 077
out=$(mktemp -d)
uv run python -m foundry_build.daily_reference var/study/daily > "$out/daily.json"
uv run python -m foundry_build.return_reference var/study/original var/study/active var/study/transfer > "$out/returns.json"
cmp "$out/daily.json" docs/evidence/workstation/daily.json
cmp "$out/returns.json" docs/evidence/workstation/returns.json
MPLBACKEND=Agg uv run python -m foundry_build.daily_plot "$out/daily.png"
MPLBACKEND=Agg uv run python -m foundry_build.return_plot "$out/returns.png"
```

The daily checker recomputes returns and drawdowns from each equity path.
The minute checker reads the original bytes, estimates Ridge by covariance,
sorts the calibration deviations independently and reconstructs fills and
marks with a signed cash account. The checked run used Python 3.13.11,
NumPy 2.5.3, Seaborn 0.13.2 and Matplotlib 3.11.1. Last-bit numerical
differences and rendering can vary across platforms. Inspect any mismatch.

Neither simulator verifies current liquidity, execution priority, short
availability, taxes or future profitability. The next useful test requires
unseen dates, licensed point-in-time data, precommitted costs and prospective
paper reconciliation. These examples do not satisfy a capital gate.
