# What the crypto rules earned after costs

The weekly rule made 10.9% in 2025 and lost 8.7% through December 28, 2026.
Over those 727 days it finished about 1.3% above its starting value.
Daily Bitcoin lost about 19.4%. Buying and holding Bitcoin lost about 47.6%.
These are historical simulations. Cash earned zero in the comparison.

![Simulated net returns in 2025 and through December 28, 2026. No rule was positive in both periods.](evidence/crypto/calendar.png)

For the weekly rule, multiply 1.109 by 0.913 and subtract one. The result
is about 0.0125, or 1.25%. The annual figures were rounded to one decimal
place before that calculation. The combined figures in the chart are
therefore estimates. An average gain of 0.5% of **starting** capital per
calendar day would require a total gain of 363.5% over this period. None
came close. A count of individual days above 0.5% answers a different
question.

## The earlier gains matter

The table uses one cost assumption across all six rows. The first column
covers development on 2019 through 2022. The calendar columns cover the
later comparison. The last two columns use the entire later period,
January 1, 2023 through December 28, 2026.

| Rule | Development CAGR | 2023 | 2024 | 2025 | 2026 to Dec 28 | Later CAGR | Worst drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekly trend | 27.0% | +39.6% | +29.5% | +10.9% | −8.7% | 16.4% | −24.5% |
| Daily Bitcoin | 81.5% | +119.1% | +60.5% | −4.7% | −15.4% | 29.8% | −33.9% |
| Weekly + 50-day filter | 29.2% | +37.5% | +26.6% | +2.5% | −9.6% | 12.7% | −24.2% |
| Volatility mix | 83.3% | +109.5% | +33.6% | −12.6% | +2.0% | 25.7% | −39.1% |
| Hold Bitcoin | 45.2% | +154.6% | +121.3% | −6.3% | −44.1% | 31.1% | −65.4% |
| Hold ten coins | 16.9% | +96.7% | +44.6% | −40.9% | −38.5% | 0.8% | −75.9% |

CAGR is the compound annual growth rate, using 365 days per year.
Drawdown is the largest percentage fall from a running high in daily
closing value. The weekly rule averaged 24.6% invested, compared with
47.9% for daily Bitcoin. Time in cash helps explain why lower drawdown
alone is weak evidence of forecasting skill.

A simulated $500 grew to $915.76 under the weekly rule and $1,417.96
under daily Bitcoin over the full 1,458 days. Dividing the net gains by
the original $500 and by 1,458 gives about 0.057% and 0.126% per calendar
day. The strong 2023 and 2024 returns explain how both could finish ahead
despite their later losses.

## What the screen tested

The [two runner rules](crypto-paper.md#choose-the-question-first) share
a 28-day trend condition. The extra weekly filter moves to cash when
Bitcoin falls below its 50-day average. The volatility mix weights four
strategies monthly by inverse 60-day volatility. They cover Bitcoin trend,
three-coin rotation, a breakout and a ten-coin basket. The reference basket
returns to equal weights weekly. No candidate borrows.

The development screen selected three finalists. Each needed to beat
weekly trend on annualized return, reach an annualized Sharpe ratio of
0.8 and have a positive mean daily return in each half of the later
sample. The lower-risk track also required at most 5% of overlapping
42-day windows to lose 15% of their starting balance from a running high.
These windows overlap and cannot be counted as independent trials.

All three finalists failed. Daily Bitcoin, the filtered weekly rule and
the volatility mix each had a negative mean return in the second half.
The filtered weekly rule also trailed weekly trend. Weekly trend itself
was the reference in this screen. The original weekly study used 0.30%
per side and reported 17.3% annual growth and a 7.8% loss in 2026.
The common 0.40% cost here changes those figures to 16.4% and 8.7%.

The later period had already been used for the weekly study. The
development search across many choices also leaves room for selection
bias. Its block resampling check gave a p-value of 0.10 against cash
and 0.70 against holding Bitcoin. Those checks were conditional on the
selected components. Reusing the same dates to change the rules would
make the next comparison harder to interpret.

## What a simulated fill assumes

We converted [Binance Vision](https://data.binance.vision/) spot prices
in USDT into simulated portfolio returns. The derived results, including
the calendar chart and its data, carry the
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).
These terms apply to the derived results. No raw prices accompany them.

The universe used Bitcoin and ten other coins ranked by the previous
December's trading volume. A signal saw closed data. The simulation
used the next available hourly opening price and charged 0.40% per
purchase or sale. It marked positions at the close without forcing a
last-day sale. After seven days without a price it applied a 10% haircut
to the last price and sold. The study excludes taxes.

The simulation initialized weekly signals at the close before the first
day, even if that close was not on Sunday. The runner uses a Sunday
trend for daily Bitcoin and buys weekly only on Mondays. The runner
also waits for publication, uses a separately approved list of tradable
symbols and may miss a fill. Day-end losses cannot reproduce a trigger
that depends on two intraday readings.

Raising the cost to 0.60% each way reduced annual growth from 16.4% to
14.4% for weekly trend and from 29.8% to 25.5% for daily Bitcoin. Keeping
0.40% and delaying fills by a day gave 16.1% and 27.5%. These are cost
and timing scenarios. They do not measure actual execution quality,
market impact, depth or capacity. See [Alpaca's paper trading guide](https://docs.alpaca.markets/us/docs/paper-trading)
for the limitations of its separate simulation.

## How to judge the next 42 days

Freeze the rule, starting value, universe and dates before the first
decision. Take one observation per UTC day. Keep idle days, failed
decisions and days spent in cash. Compare against cash and a passive
benchmark on those same dates with consistent costs. Report missing
valuations, fees, turnover, time invested, drawdown, unresolved orders
and realized versus open gains. Flag incomplete results instead of
filling gaps with zeros. An exit attempt is an operational event, even
when it cannot fill.

Use net change divided by starting capital and elapsed calendar days for
the daily target. Over 42 days the 0.5% hurdle is 21% of starting money,
or $105 on $500 and $210 on $1,000. Report it separately from compounded
growth. Freeze any revision as a new experiment on future dates. Even
42 complete days would be a short observation of a weekly strategy.

## Recreate the figure

[Results](evidence/crypto/results.json) contains aggregate measurements
and input digests. The [drawing script](evidence/crypto/render.py) checks
the input digest and writes a new PNG. It reads no prices, contacts no
provider and runs no strategy. Recreating the plot checks the arithmetic
and presentation. Reproducing the underlying backtest requires separate
access to the original data and research environment.

Use a separate documentation environment with Python 3.13, Seaborn
0.13.2, Matplotlib 3.11.1, pandas 3.0.5 and NumPy 2.5.2. No chart
library is added to a worker, the application or the service image.

```sh
python -I docs/evidence/crypto/render.py /path/to/new-calendar.png
```
