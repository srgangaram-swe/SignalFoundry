# Rehearse a lost paper order acknowledgment

Run this offline check before you connect a paper account. It exercises the
paper engine, the Alpaca adapter's response parsing and the SQLite journal
with a fictional venue. The server can stay off. Paper qualification remains
absent and authorized live capital remains **$0**.

## Run and inspect

From the repository root with the [locked environment](../CONTRIBUTING.md)
installed, run

```sh
.venv/bin/python -m signal_foundry.trading.paper_drill
```

The command takes no account, profile, order or state arguments. Check for
`offline-simulation`, `fixture_only: true`, zero broker submissions and zero
paper sessions added. All values are simulated. The two processes run one
after another with fresh interpreters. The second must recover the first
process's unresolved purchase from disk.

1. The first worker checks three synthetic quotes and last trades. Moving
   the venue clock back 30 seconds must block both the account check
   (`market_clock`) and the rule check (`market_session`).
2. A separate synthetic configuration exercises order admission with the
   configuration flag set but no qualification dossier. The real cycle
   refuses the missing file (`resource_unavailable`) before creating an
   intent. The worker stops that journal. The second worker must see
   `paper_disabled` on the same cycle after restart.
3. The fill exercise uses a different, disabled journal. It starts with a
   scripted balance and fixed intents. No strategy selects these orders.
   The venue records the buy, then drops its reply (`provider_uncertain`).
   The first lookup after restart finds nothing (`submission_unknown`).
   A second claim on the same intent must fail (`dispatch_conflict`).
4. The receipt becomes visible. The engine reconciles each row below
   twice. Check for two simulated dispatches and two acceptances overall,
   one purchase and one sale.

| Simulated observation | Cumulative quantity on this order | Average price (USD) | Cash (USD) | Shares held |
| --- | ---: | ---: | ---: | ---: |
| Opening balance | — | — | 1,000.00 | 0 |
| Partial buy | 1 | 24.98 | 975.02 | 1 |
| Completed buy | 2 | 24.99 | 950.02 | 2 |
| Completed sale | 2 | 24.97 | 999.96 | 0 |

The second share costs $25.00. The completed purchase replaces the partial
observation. Counting both as separate purchases would overstate inventory.
The independent check subtracts $24.98 and $25.00, then adds two sales at
$24.97. It requires exact Decimal cash, average prices and quantities. A
one-cent difference fails here even within the engine's operational tolerance.
The four-cent loss is scripted. This exercise measures neither performance
nor fill probability.

## Isolation and failure handling

The [launcher](../signal_foundry/trading/paper_drill/__init__.py) gives the
two workers only a fixed executable search path, an empty input and the
new private working directory. Each has a ten-second deadline and a 4 KiB
combined output limit. The only transport is the
[local fixture](../signal_foundry/trading/paper_drill/_venue.py). A Python
audit hook rejects socket and subprocess requests during the exercise.
This is a guard against accidental calls in trusted code. The fixture
intents lack the authorization fields required by the HTTPS transport.
No credentials, operational journals or saved measurements are needed.

Control-C interrupts the exercise. A failed check exits unsuccessfully
without a success report. The launcher removes its own temporary directory
on exit. Review the [fault tests](../tests/test_paper_drill.py) with
`.venv/bin/python -m pytest tests/test_paper_drill.py` before repeating a
failed rehearsal. Never delete an operational journal to clear uncertainty.

## What still needs verification

For a real read-only paper check, use the
[disabled profile and bound account](paper-operations.md#setup-and-account-binding).
Inspect `paper probe`, `paper market` and `paper market-status` as described
in the [market guide](paper-operations.md#watch-the-market-without-order-permission).
Only an actual observation can establish current feed access. A historical
snapshot cannot establish a current opportunity.

For an incident in a real paper campaign, use the
[original profile, release and journal](paper-operations.md#operate-inspect-and-stop).
Run `paper stop`, check outstanding orders directly at the broker, and
reconcile the original intent. Never repeat a submission after a missing
response. A stop cannot recall a request or sell a position. Cancellation
requires a separate authorized action. Preserve the journal and audit
before restoring any earlier version. Keep all account data private.

The [capital review](operator-workstation.md#check-readiness) retains all
17 requirements. A prospective campaign alone needs at least 42 calendar
days, 30 scheduled sessions and 20 reconciled flat observations. Licensed
point-in-time data, independent strategy and risk review, account controls,
release checks and a new dated owner authorization remain separate gates.
Neither this drill nor the [manual ticket rehearsal](operator-workstation.md#practice-one-order)
can grant permission to trade. See the [paper](adr/0003-bounded-paper-operations.md)
and [capital](adr/0006-manual-capital-review.md) decisions.
