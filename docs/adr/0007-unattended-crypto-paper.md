# ADR 0007. An unattended runner for simulated spot crypto orders

Accepted December 31, 2026. This decision covers the paper-only CLI in
[#46](https://github.com/srgangaram-swe/SignalFoundry/issues/46).
Starting a campaign requires a separate local approval. The live capital
ceiling remains $0.

## Why separate the runners?

The [stock desk](0003-bounded-paper-operations.md) uses market sessions,
whole shares and an explicit start. The crypto rules can hold fractional
positions through a week, including weekends. Reusing the stock session
logic would change what a stop or an expired session means.

This decision supersedes the stock-only scope of the paper path described
in [ADR 0006](0006-manual-capital-review.md) for this one command. It leaves
stock admission, manual confirmation for live orders and every capital
gate intact. There is no web endpoint for this runner.

## Decision

Use one Mac login, one dedicated paper account, one process lock and
one active ledger. Bind each single-use approval to the account digest,
installed Python source identity, rule, symbols, dates, starting amount
and drawdown setting. The weekly campaign may start with $100 to $500.
Daily Bitcoin may start with $100 to $1,000. Both may reinvest gains.
No leverage, borrowing or short orders are in scope.

The operator reviews the approval outside the application. A local name
records who requested a hold. Anyone who controls the login can supply
that name or replace files. File permissions, checksums and the process
lock protect against mistakes, not a compromised host. The code digest
covers the Python files under `signal_foundry`. It excludes dependencies,
the interpreter, local data, and running memory. Keep the installed build
and its environment fixed for the whole campaign.

### What can reach the broker?

1. Read the account, outstanding orders, balances and quotes. A mismatch in
   account identity, a foreign position or an unexplained open order freezes
   trading. An unavailable read blocks a new submission.
2. Size trades from the campaign balance and its saved targets. Sell before
   buying. Check the quote age, limits, available quantity and cash. Normal
   limit orders reach at most 0.25% past the quote. An exit may reach 1%
   below the bid. A buy also needs a spread at or below 1% of the bid.
3. Commit one intent to SQLite before sending. Recheck the order, deadline
   and holds just before writing its body. A simultaneous stop can still
   race bytes already in flight. Acknowledgment alone cannot settle a fill.
4. Look up the original client ID. Keep partial reports, reconcile cash,
   holdings and fees, and only then settle. Never resend an uncertain
   submission. A cancellation needs a matching open order. It can still
   go through during a freeze. A cancellation request cannot prove a fill
   was prevented.
5. After two minutes, at least three empty observations, no known broker ID
   and matching balances, the runner can mark a submission absent. It
   reserves the exposure, blocks another purchase of that coin while the
   purchase is missing, and revisits up to five missing IDs per step.
   A missing purchase must still allow a sale of confirmed holdings.
   Later fills must reconcile. Contradictions or persistent disagreement
   can freeze the campaign.

### How a run ends

A pause blocks purchases. Independent holds survive another party's resume.
Expiry ends new buying and leaves holdings in place unless a permitted
sale applies. An exit or loss requests sales and blocks new purchases.
A freeze blocks new buys and sells, including an exit. No automatic
unfreeze follows a restart.

The largest permitted drawdown setting is 15% of **starting capital**.
Two qualifying low readings trigger an exit attempt. The reference high
uses the lower of two confirming readings. Each pair needs the same set
of held symbols and newer quotes for all of them, or at least a minute
between readings. Gaps, stale quotes, partial fills, fees or a freeze can
produce larger losses. See the [worked example](../crypto-paper.md#what-the-loss-setting-means).

Keep the old ledger. For a new campaign on the same account the runner
checks agreement again and carries forward potential late fees. The
minimum one-day wait for unresolved orders is a local assumption. There
is no guaranteed deadline after which a delayed report becomes impossible.

## Alternatives and consequences

A process per request would isolate each call at higher startup cost.
This runner uses bounded requests and a 140-second alarm per step.
A timeout can end the process after an order left the machine. The next
start requires the same code and reconciliation. No supervisor is installed
by this release.

Freezing on every missing response would stop even a confirmed risk-reducing
sale. Reserving uncertain purchases allows that sale while preserving an
audit trail. This choice depends on the venue enforcing spot inventory.
An open-order list can still be lost if the next read fails before the list
is recorded. The runner has to check again.

A broker simulation measures operational behavior. Historical simulations
used a different venue, fill model, and in some cases a different universe.
The [comparison](../crypto-study.md) cannot establish a profitable strategy.

## Recovery and rollback

Follow the [operator checks](../crypto-paper.md#when-an-exit-stalls) before
stopping or switching builds. Preserve the journal and reconcile the actual
paper account. Revert through the protected branches when safe. A release,
revert or stopped process cannot cancel an outstanding order or close a
position.
