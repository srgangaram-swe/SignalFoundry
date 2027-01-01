# When does a more complicated rule help?

Moving from Bitcoin into Ether when Ether led looked promising. The switch
raised annualized growth from **29.8% to 36.6%** in the later simulation.
Double the assumed trading costs and the order flips. Bitcoin's daily trend
rule returned **21.3%** a year and the switching rule returned **18.0%**.
One more day of delay also erased the lead.

![The daily trend beats the switch into Ether in both cost and timing checks. Buying near support loses money in all three cases.](evidence/tools/sensitivity.png)

These are historical simulations of fractional trades. None of the three rules
chosen in advance cleared the comparison. They do not change a paper campaign.
The [four Python modules](#try-the-calculations) let you check the underlying
calculations offline.

## How we picked the rules

We compared eleven ideas with holding Bitcoin and following its daily trend. We used January 1, 2020 through December 31, 2022 to choose
one rule per family. The families tested movement across coins, support and
resistance, and trend signals. We picked the highest Sortino ratio in each
family among rules that met all four conditions.

- Make money in both halves of the selection period.
- Keep the worst fall from a peak within 60%.
- Stay profitable when each trade costs twice as much.
- Retain at least half the annualized growth with a day's extra delay.

**Bold rows** are those three choices. We compared them with the daily trend
from January 1, 2023 through December 28, 2026. A rule had to beat the trend
on both growth and Sortino, make money in each half and stay profitable at
double cost. Picking the rising ADX rule after seeing its 32.4% would change
the test. The later period already appeared in earlier work. With 126
previous rules tried, these dates cannot serve as a fresh test.

| Rule | Selection | Later | Sortino | Worst fall | 2× cost | Day late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold Bitcoin | 31.8% | 31.1% | 1.221 | -65.4% | 31.0% | 31.0% |
| Daily Bitcoin trend | 82.3% | 29.8% | 1.638 | -33.9% | 21.3% | 27.5% |
| **Trend, cash on turbulent days** | 53.2% | 12.2% | 0.958 | -34.1% | 0.9% | 8.8% |
| Trend, cash while coins are tied together | 63.1% | 14.3% | 1.000 | -50.2% | 9.1% | 10.5% |
| Forecast each coin from the others | 100.1% | 3.8% | 0.520 | -78.9% | -14.6% | -2.8% |
| Rising coins least tied to Bitcoin | 102.5% | -21.6% | -0.135 | -83.0% | -32.8% | -28.2% |
| Buy above SVM resistance | 33.0% | 28.1% | 1.521 | -50.4% | 25.3% | 21.8% |
| **Buy near SVM support** | 6.1% | -6.3% | -0.333 | -28.1% | -11.2% | -5.3% |
| Trend, cash after support breaks | 38.6% | 24.8% | 1.438 | -37.2% | 17.7% | 24.5% |
| Four-week breakout | 74.2% | 8.5% | 0.637 | -43.3% | 4.9% | 7.1% |
| 4, 9 and 18-day averages | 33.7% | 14.1% | 0.898 | -42.9% | 5.2% | 14.9% |
| Trend, entered while ADX rises | 73.6% | 32.4% | 1.833 | -29.0% | 28.0% | 32.4% |
| **Trend, in Ether while it leads Bitcoin** | 152.9% | 36.6% | 1.637 | -33.9% | 18.0% | 19.9% |

Selection and Later show compound annual growth over 1,096 and 1,458 calendar
days. The remaining columns cover the later period. Worst fall is the largest
drawdown from a peak. The final two columns each change one assumption and
report annual growth again. The [year-by-year returns](evidence/tools/results.json)
show how unevenly the gains arrived. For example, the daily trend gained
119.1% in 2023 and lost 15.4% in the part of 2026 we observed.

The Sortino ratio here is the mean daily return divided by the root mean
square of negative returns, counting positive days as zero in the denominator,
then multiplied by the square root of 365. The switch into Ether scored 1.637
against 1.638 for the daily trend. That difference misses the rule we wrote
down. We have no evidence that a gap of 0.001 would persist.

Trades fill at the next daily open. Each purchase or sale costs 0.40% for
Bitcoin and Ether and 0.60% for other coins. Cash earns nothing. These fixed
charges cannot tell us whether we could fill a particular size at that price.
We have no independent estimate of queue position, partial fills, changing
spreads, market impact or taxes here.

## Moving together is different from moving first

The average same-hour correlation with Bitcoin was 0.683 in the later period.
Pair Bitcoin's return with the other coins **one hour later** and it was
-0.0126. After a 1% Bitcoin move, the next hour's average move in the same
direction was about -0.02%. A large same-hour correlation can matter for
portfolio risk even when it tells us little about the next hour. Neither
comparison shows that Bitcoin caused the other moves.

## Support depends on when you can see a swing

![An invented price breaks below a support line on day 139. The fit uses only earlier days.](evidence/tools/lines.png)

To call a high a local peak, we need three earlier days and three later
days. A peak on Monday can first enter the fit on Thursday after the day's
prices are known. The same delay applies to lows. A linear support vector
machine (SVM) fits a band to those two sets of points in log price. It allows
exceptions. A price can cross a line.

As a separate check we compared fitted lines with 200 sets drawn through
randomly chosen swings. In the later close-to-close comparison, buying near
support beat 26% of those sets, exiting on a break beat 32% and buying above
resistance beat 69%. These are rankings against alternative lines. They
provide neither a significance test nor a new estimate of next-open returns.

## A hedge can run out of margin

We also simulated buying a coin and shorting the same quantity of its
perpetual contract. If both prices rise equally, the coin gains what the
short loses. That does little good if the gain sits in the coin and the
short needs collateral now. Funding can also run in either direction.

Half the starting balance went to Bitcoin and half to Ether. Each side
started with two thirds in the coin and one third in margin. The simulation
reset each hedge weekly and split the balance monthly. It charged 0.40%
per side on spot, 0.10% on the contract and 0.50% on the monthly transfers.
Neither cash nor margin earned interest.

| Separate carry simulation | Observations | Annual growth | Worst fall |
| --- | ---: | ---: | ---: |
| Jan 4, 2020 to Dec 25, 2026 | 2,548 days | 4.0% | -12.4% |
| Apr 2, 2022 to Dec 25, 2026 | 247 weeks | 1.4% | -0.8% |

Doubling costs reduced full-period growth to 3.0% a year. The Bitcoin
simulation lost its margin in the hour starting 01:00 UTC on July 26, 2021
and stayed in cash afterwards. This is a model outcome. We used the highest
traded price in that hour. A venue's mark price, contract increments,
collateral rules and liquidation charges could give a different result.

### Data and limits

The [published aggregates](evidence/tools/results.json) include the input
periods, cost schedules and hashes of the original protocols and code.
The figures and tables use [Binance Vision](https://data.binance.vision/)
spot and perpetual prices and funding records. These derived historical
results are available under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and the [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).
The invented price example uses no exchange data. Rebuilding a figure from
aggregates does not rerun the study. An independent rerun would require the
original dated market files and research code. No private observations,
paper returns or broker statements are in this export.

## Try the calculations

The modules take NumPy arrays and do no I/O. This example uses invented
numbers. In the last calculation the short earns a 0.3% funding payment on
two thirds of the account. With flat prices and no fees the balance goes
from 1 to 1.002.

    import numpy as np
    from signal_foundry.trading import carry, comovement, mixing, support

    day = np.arange(120)
    close = 100 * np.exp(0.002 * day + 0.07 * np.sin(2 * np.pi * day / 21))
    band = support.lines(close * 1.01, close * 0.99)
    if band is not None:
        print(band.at(119))

    daily = np.random.default_rng(1).normal(0.0005, 0.02, size=(800, 3))
    print(comovement.follows(daily, leader=0, lag=1))
    moves = range(0, len(daily), 28)
    mix = mixing.blend(daily, moves, "lowest_variance", cap=0.6, fee=0.005)
    print(np.prod(1 + mix.returns) - 1, mix.moved)

    price = np.full(3, 100.0)
    hours = carry.Hours(
        price, price, price, np.array([0.0, 0.003, 0.0]), np.array([True, False, False])
    )
    hedge = carry.replay(hours, coin_fee=0.0, contract_fee=0.0)
    assert np.allclose(hedge.value, [1.0, 1.002, 1.002])

Use float64 arrays, simple returns like 0.01 for 1%, and rows in ascending
time order. Align times, units and instruments before calling these functions.
They see row numbers and cannot detect a missing date or a future revision.
Cut the input at the last observation available to the decision. The
[tests](../tests/test_strategy_tools.py) include examples with missing hours,
unusable inputs, and changes to future rows.

### Signals

- [Support](../signal_foundry/trading/support.py) accepts at most 500 daily
  high and low pairs. Tied extremes count. It needs at least three confirmed
  swings of each kind. A flat series or a fit with no usable upward direction
  returns None. The fit balances the two classes and checks the gap between
  the objective and its lower bound. For p points, at most 1,000, the kernel
  uses O(p²) space and the solver takes O(p² + sp) time for at most
  s = 100,000 updates. An invalid price or failed fit raises SupportError.
  The pictured example fits days 1 through 120 once. It counts two closes
  below support or one more than 3% below as a break.
- [Comovement](../signal_foundry/trading/comovement.py) uses rows of equal
  duration. Lag zero compares the same row. Lag one compares the leader with
  the next row of each column. At least three aligned rows must remain.
  Absorption measures the fraction of correlation variance in the largest
  components. Turbulence compares the last row with the mean and covariance
  of earlier rows. It halves off-diagonal covariances and divides squared
  Mahalanobis distance by the number of assets. A constant column or
  nonfinite input raises ComovementError. For n rows and d assets,
  correlations with one leader cost O(nd). The matrix methods take
  O(nd² + d³) time and O(nd + d²) working space.

### Splitting an account

[Mixing](../signal_foundry/trading/mixing.py) takes one column per strategy.
A move on row 31 sets the weights **before** earning row 31's return. Supply
the first row of each month for monthly decisions. The example uses four
weeks instead. Each move must be unique. Opening is free. Later trades pay
on both purchases and sales, using the gross change in target holdings.
The output records each allocation, daily net returns and total turnover.
After a complete loss the account stays empty.

| Scheme | Decision rule |
| --- | --- |
| equal | Divide the account evenly. |
| calm | Weight by inverse volatility over 60 rows. Skip constant columns unless all are constant. A single moving part can receive the entire account. |
| lowest_variance | Minimize portfolio variance over the previous 365 rows. |
| best_ratio | Maximize estimated average return divided by standard deviation over the previous 365 rows. Stay in cash when no allowed mix has a meaningful positive average. |

Before a scheme has enough history, it uses equal weights. Every scheme
checks that the cap is feasible. Only the two optimizers enforce it when
choosing weights. For two parts the cap must be at least 0.5. A single part
needs 1. Weights can drift between moves. A daily loss below -100%, a gain
above 1,000,000 in simple return units or an infeasible cap raises MixError.

The optimizers halve the off-diagonal sample covariances and add 10⁻¹² to
each diagonal. The ratio rule treats gains at or below one billionth of the
largest absolute mean as zero. Each weight can sit at zero, at the cap or
between the two. Each case gives a candidate. We test the best candidate
with a floating-point first-order check. If the estimated improvement in a
feasible direction exceeds the relative tolerance of 10⁻⁸, we reject the
answer. This check can lose digits when gains or variance nearly cancel.
For example, with five almost perfectly offsetting strategies, tiny changes
in rounding can matter more than the remaining portfolio variance. Do not
interpret the check as an exact certificate.

With d strategies the worst case takes
O(3ᵈ d³) time per decision and O(d²) solver space. This is why the API stops
at eight strategies. The replay validates the input once, reads at most 365
prior rows per decision, and stores n returns plus d weights per decision.

### Replaying a hedge

[Carry](../signal_foundry/trading/carry.py) reads hourly spot opens, contract
opens, contract highs, funding rates and a Boolean rebalance schedule.
Use zero when no funding is due. A missing rate raises CarryError. A missing
price is NaN. The model carries the last opening price forward for valuation
and waits for both markets before trading. A missing high leaves the
intrahour margin check unobserved. This is a limitation even if later prices
are available.

At each opening the model books the contract change and the funding on
the previous position. Below 20% margin it requests a rebalance. Below
5% it assumes the short loses its margin and sells the remaining coin
when it can. An intrahour high first affects the following opening.
The last opening ends the test. This is one fractional hedge, without a
final exit charge on any open position. Replay takes O(n) time and uses
constant working space in addition to the input and the n account values.

### Rebuild both figures

Use the [separate plotting environment](crypto-study.md#recreate-the-figure).
The [renderer](evidence/tools/render.py) checks the aggregate digest before
writing to a new directory. It does not download data or contact a broker.

    python -I docs/evidence/tools/render.py figures
    python -m pytest -q tests/test_strategy_tools.py tests/test_readme_results.py
