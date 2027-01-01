# Run a crypto rule on paper

Use this Mac-only CLI for a **separately approved simulation** on Alpaca.
It can send paper orders without a prompt for each trade. Live capital is
$0. Installing, testing or merging the code starts nothing. The
[decision record](adr/0007-unattended-crypto-paper.md) explains the limits.

If a campaign already exists, use its original installation. Check
[status and recovery](#when-an-exit-stalls) before starting anything else.
Never run a second copy on another machine.

The top-level help still calls this the weekly rule. The command reads
the actual rule from the approval file. Verify that field before use.

## Choose the question first

| Rule | Eligible purchase day, UTC | When it holds a position | Starting range |
| --- | --- | --- | --- |
| `coins-weekly` | Monday | Bitcoin and the individual coin both rose over the previous 28 days at Sunday's close | $100 to $500 |
| `bitcoin-daily` | Every day | Bitcoin rose over the 28 days ending on the last Sunday and yesterday's close exceeded its 50-day average | $100 to $1,000 |

Both rules read 91 closed days. The weekly rule divides the money into ten
equal slots. A coin gets at most one slot. It gets less when its annualized
30-day volatility exceeds 40%. An empty or ineligible slot stays in cash.
Daily Bitcoin targets either the full campaign balance or cash. If it
already holds at least 95% of a positive target, it leaves the position
alone. A zero target still requests a sale.

The [historical comparison](crypto-study.md) includes the losing years.
The runner uses Binance closes in USDT for decisions and Alpaca quotes in
USD for simulated orders. Publication delays, the available coins and the
limits on fills all differ from the historical study. Treat the paper run
as a new operational test.

## Before creating a campaign

1. Use a dedicated Mac login, AC power, a synchronized clock and a private
   folder. Keep the Mac awake and avoid other writers to this paper account.
   The lock covers one computer. It cannot detect another machine in advance.
2. Review the [paper credential setup](paper-operations.md#setup-and-account-binding).
   The CLI reads only the configured paper items from macOS Keychain.
   Do not share credentials, the account ID or its digest. Use a dedicated
   active paper account with crypto enabled, enough cash, no open orders,
   no outside positions and no tradable balances. Inspect residual dust too.
3. Verify the installation offline, before granting it access. From the
   reviewed checkout, run the following commands. The second prints the
   code identity after comparing the wheel with the checkout.

   ```sh
   uv run --locked --isolated --no-dev --no-editable signal-foundry crypto-paper --help
   uv run --locked --isolated --no-dev --no-editable python -I foundry_build/check_installed.py
   ```

4. The isolated commands checked temporary installations. Install the
   reviewed wheel and locked dependencies in a dedicated environment.
   From the same reviewed checkout, check that environment with its own
   interpreter. Use the full path to its executable in place of the example.

   ```sh
   /path/to/paper/bin/python -I foundry_build/check_installed.py
   /path/to/paper/bin/signal-foundry crypto-paper --help
   ```

   Stop if either command fails or the digest differs from the reviewed
   value. Use this environment's `signal-foundry` for all commands below.
   Keep it fixed for the whole campaign. The digest covers Python source
   under `signal_foundry`. It excludes the interpreter and dependencies.
5. Give the approval file owner-only permissions. It must be a local JSON
   object no larger than 16 KiB. Obtain an explicit decision covering all
   fields. The file is a record of that decision. The program cannot verify
   who wrote the text.

| Field | Required value |
| --- | --- |
| `account` | Lowercase SHA-256 of the exact UTF-8 paper account `id`, without an extra newline. Keep private. |
| `code` | Reviewed installed source digest |
| `approved` | The dated approval for this exact campaign, up to 400 characters |
| `rule` | Choose the rule explicitly. An omitted rule defaults to weekly. |
| `coins` | Daily uses only `["BTCUSDT"]`. Weekly uses a sorted array of 1 to 10 distinct eligible USDT pairs excluding Bitcoin. Fix the list before starting. |
| `year`, `start`, `days` | Start year, ISO calendar date and duration of 1 to 120 days inclusive. Weekly stays inside one calendar year. |
| `capital`, `loss_pct` | Integer starting dollars in the chosen range and an integer from 1 to 15 |

## Start once

Only an operator with the separate local approval may take these steps.
Both commands can contact the provider. The second can submit simulated
orders. Keep the approval file out of the checkout.

```sh
signal-foundry crypto-paper new --approval /path/to/private/campaign.json
signal-foundry crypto-paper run
```

`new` checks the approval, account and prior ledger. Once it succeeds,
restart with `run` alone. Do not repeat `new` after a lost reply. Check
the ledger first. Only `new` and `run` reject a mismatched code identity.
The other commands can read or change the same ledger from a different
build. Use the approved installation for every command. Neither the global
`--root` flag nor the shell's home variable selects another ledger.

The first decision can take several passes to collect history. A missing
Bitcoin day or a missing latest file blocks the decision. The weekly rule
waits until noon UTC for older gaps in other coins, then applies its
minimum history checks. If no decision is possible by the end of the day,
that purchase window closes. There is no new sell signal either. The
runner can still work toward the previous target or process an exit.
Check the saved decision date against UTC.

## Watch and control a running campaign

Run commands from the approved installation in another terminal.
Use your assigned local name for `--by`. Only the owner should use
`owner`. The name records intent and provides no authentication.

| Command after `signal-foundry crypto-paper` | What changes |
| --- | --- |
| `status` | Reads the local journal and quote archive age. It does not query the account. |
| `watch` | Checks once for a silent process, stale valuations, missing archives and a delayed exit. It does not start a timer. |
| `pause --by operator` | Adds a pause on new purchases. Permitted sales and cancellation can continue. |
| `resume --by operator` | Removes that caller's pause. An owner resume removes all pause requests. Other causes stay in force. |
| `exit --by operator` | Permanently ends buying for this campaign and asks the runner to sell confirmed holdings. An exit cannot undo a freeze. |
| `freeze --by operator` | Permanently blocks buys and sales for this campaign. A later exit cannot sell. The runner can still reconcile and cancel a verified working order. |

Use `pause` for a temporary stop. No crypto command clears an `exit`,
`loss`, `freeze` or `untrusted` hold. An exit or loss ends buying for
the rest of this campaign. A freeze or an untrusted account also blocks
exit sales. A person must then review any position directly at the paper
broker. A failed power, wake, clock or connection check stops purchases
without requesting a sale.

The last day counts in full. At the midnight UTC that ends it, buying
and new strategy decisions stop. A later change in trend cannot trigger
a sale. While the runner stays on, it can still process a sale already
decided, a loss trigger or an explicit exit. Expiry leaves any remaining
positions open. Desktop notifications can be missed.

## What status can tell you

During a purchase, a report may still show the order waiting or it may
show the resulting holding. The command reads the holdings, orders, holds,
valuation and last decision together. It uses that same decision to check
whether a day or week was missed. A late fill can therefore move from
missing to held without disappearing between two parts of the report.

The report describes a local commit. The runner can commit again before
you see the output, and the broker can be ahead of the ledger. Check the
age of the last step and valuation. Quote archive age comes from a
separate file and can change independently. A blank holdings list alone
cannot establish that the account is flat.

Keep the campaign folder owner-only (0700) and the ledger an owner-only
regular file (0600). The reader rejects links, unsafe permissions, missing
position entries and invalid reported amounts. It opens the ledger read-only.

If the campaign changed while the reader was opening it, the command
can refuse the report. Confirm the intended campaign before reading again.
If the ledger is missing, locked or unreadable, keep it intact and check
the paper account directly. Never send a replacement order based on a
missing report. See the [concurrent writer tests](evidence/status/README.md)
for examples and limits. Keep an active campaign on the installation
approved for it. Changing the runner changes its code identity.

## What the loss setting means

Suppose the campaign starts with $1,000 and reaches a confirmed high of
$1,200. At 15%, the allowed drop is $150. Two qualifying readings at or
below $1,050 trigger an exit attempt. The high can rise as gains compound.
An exit can fill at a worse price, fill in part or remain blocked. The
setting cannot guarantee a maximum loss.

## When an exit stalls

1. Read `status`. Check `seconds_since_last_step`, `last_valued`, `holds`,
   `held`, `order_waiting` and `orders_never_found`. A fresh heartbeat, a
   queued exit or an empty waiting slot alone cannot establish that the
   account is flat.
2. Compare positions, open orders, fills, fees and cash directly with the
   paper account. Keep the original ledger. An uncertain purchase can arrive
   after a sale. Keep watching until the reported holdings agree and every
   unresolved submission has an explanation.
3. If the process stopped, use the original build and ledger for recovery.
   If an order stays inconsistent for ten minutes, the runner can freeze.
   A `freeze` or `untrusted` hold blocks sales. A person must investigate
   before taking any further action. Do not issue a duplicate order or
   try to clear a freeze with `resume`.
4. Check `orders_never_found` and any small residual balances. An absent
   purchase blocks another buy of that coin until the runner finds and
   reconciles it. For daily Bitcoin this can block all purchases for the
   rest of the campaign. A confirmed holding can still be sold if the
   other controls allow it.
5. Act as soon as a discrepancy appears. The hour-long exit warning is a
   backstop. Never delete state, change the clock or create another campaign
   to bypass an unresolved exit.

## Before a new campaign

Keep the old ledger. The old campaign must have expired or reached an
exit, loss, freeze or untrusted hold. The runner requires at least 24 hours
from each unresolved submission. Waiting cannot rule out a late fill.
On the same account it looks up the unresolved IDs again and checks the
old balances against the broker before carrying forward possible fees.

Reconcile the account before stopping the old process. A new run needs
its own approval, no open orders or foreign positions, enough cash and
less than the minimum order quantity in each approved coin. A successful
`new` archives the previous ledger under its campaign identifier.

## Private files and failure limits

The login's home directory contains `.signal-foundry/crypto-paper/`.
`ledger.sqlite` records the campaign, decisions, order evidence and periodic
valuations. Retired ledgers preserve prior approvals. `prices/` contains
checksummed daily history. The separate `quotes.sqlite` archive is best
effort. A write failure can leave a gap without stopping the strategy.
Neither public Git nor the browser is a backup for these files.

A normal quiet step waits 60 seconds. A busy step usually waits 10 seconds.
The runner checks up to five previously missing orders per pass and bounds
each step with a 140-second alarm. The alarm may terminate the process.
The operator is responsible for supervision, restart and reconciliation.
See [ADR 0007](adr/0007-unattended-crypto-paper.md) for the assumptions
behind late reports and handover.
