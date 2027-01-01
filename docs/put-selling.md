# Sell weekly puts in a simulation

This is a research rule with a local simulated account. It has no broker
connection, no credentials and no orders. Nothing in this repository starts
it on a schedule. **The rule is unproven.** It has no approval for automated
or live use.

## Start with the invented example

```sh
uv run --locked signal-foundry put-book example
```

It runs the same code as the real book through five invented weeks, in a
temporary folder. One week falls 20%. The output shows the strike, the
quantity, the cash and the value after each step. Cash includes the premium.
Value subtracts what the open contract would cost. It reads no network and no
file of yours.

![An invented week. The put earns at most 0.9% and loses 47% if the coin halves.](evidence/puts/week.png)

A put pays its buyer when the coin settles under the strike. The seller gets
a small premium first and carries the whole loss below the strike. Backing the
sale with cash prevents borrowing. It does not prevent a large loss.

The figure uses the exact model strike and any fraction of a coin. The example
uses invented strikes $1,000 apart. A forward step uses the strikes that are
really listed. Both sell in lots of 0.01 BTC.

## The rule

1. After Friday's close, which is Saturday 00:00 UTC, compare Bitcoin's close with the one 28
   days earlier. If it is not higher, hold cash for the week.
2. Otherwise take the put that expires next Friday at 08:00 UTC. Its strike is
   the listed one nearest, in logs, to a Black-Scholes delta of 0.25. An exact
   tie takes the lower strike. A strike at or above the price is never used.
3. Sell as many lots as cash covers in full at the strike.
4. Hold to delivery. Settle at the venue's official price for that day. Never
   replace, roll or close a contract early.

The choice uses only the volatility index's last daily close, the spot price
and the strikes listed at that moment. The premium is read afterwards, so a
price cannot influence which contract is picked. The delta is a model number.
It is not the chance of a loss.

Fees are 0.03% of the coin's price at the sale and 0.015% at delivery. Each is
at most 12.5% of the option's value.

## Follow it forward

```sh
uv run --locked signal-foundry put-book step
uv run --locked signal-foundry put-book status
```

`step` settles, sells and values whatever is due, then exits. Run it once a
day, at least once between Saturday 00:00 and Sunday 06:00 UTC. It may be
repeated at any time. `status` only reads. Both use `~/.signal-foundry/put-book`
unless you pass `--folder`. The first step needs a folder that is new or
empty, so it cannot mix with another program's files. Folder and file must
belong to you alone. Only one step runs at a time.

If a spot [paper campaign](crypto-paper.md) is running, leave its installation
and its folder alone. Install this command separately. A new version of the
package has another code identity, which the campaign would refuse.

`step` reads two public sources: Binance's daily files for closes and Deribit's
public quotes for Bitcoin options that settle in dollars (USDC). Check the terms of
both for your location. Deribit does not allow publishing its data or anything
derived from it. Keep the folder, its output and any results to yourself.

| It says | What happened |
| --- | --- |
| `no sale yet` with a reason | No fitting contract, no usable bid, or a quote that is over two minutes old or from the future. The next step tries again |
| `a missed week is cash` | The window closed without a sale or a decision. Every such week is recorded |
| `waiting for the official delivery price` | The contract stays open and nothing else is sold. A price is never guessed |
| `put_book_damaged` | The records contradict each other. Nothing is added. Keep the file and find out why |
| `put_book_clock` | The clock is behind the last record, went back, or jumped. Nothing is recorded with that time. Correct the clock and repeat |
| `put_book_busy` | Another step is running or has just added a record |

`status` shows the last known value and `valued_at`, the time it was true.

## What keeps the account honest

Every opening, sale, settlement and value is a record in one local file. The
account is worked out again from all of them on every run. A record that could
not have happened is refused. Examples are a sale outside its window, a
contract that does not fit the rule, a quantity that cash does not cover and a
quote from another moment. Times are read after the answers they belong to.

A sale enters the file together with its obligation, and a settlement together
with the loss. So a step that stops halfway cannot hide either, and the next
one continues from there. The contract must settle under its own name, after
its own expiry, before another can be sold.

Each record carries a digest of everything before it, and the file counts its
records. This finds accidents. It cannot tell an older or forged copy of the
whole file from the real one.

## What the simulation leaves out

- A bid on the screen is not a fill. The book checks that the best bid is large
  enough and assumes that it stays there.
- Collateral is counted as dollars held beside the contract. Venue margin,
  forced closing, withdrawals and the value of USDC itself are not modelled.
- The dollar-settled contract has a minimum of 0.01 BTC. The more traded,
  coin-settled one needs 0.1 BTC, which a small account cannot back.
- The value between sale and delivery uses the venue's own mark.
- Interest on cash is zero.

None of this approves a live trade. The [capital review](https://github.com/srgangaram-swe/SignalFoundry/issues/12)
and the spot [paper runner](crypto-paper.md) are separate.

## Historical research

`put_replay.py` chains past sales, each to its own delivery, and measures the
result. It takes the offers from its caller. No option data or historical result
is included here, because the venue does not allow publishing them. Before a
study, fix the rule, costs, dates and pass conditions. Choose the contract from
what was known at the time, and take a later trade in that same contract as
evidence of a price. Somebody else's trade does not show that your own order
would have been filled.

## Recreate the figure

The [drawing script](evidence/puts/render.py) uses invented inputs and the same
pricing code. Use the [documentation environment](crypto-study.md#recreate-the-figure)
with Pydantic 2.13.4.

```sh
python -I docs/evidence/puts/render.py /path/to/new-week.png
```

To stop using the simulation, stop running `step`. Keep the folder.
