# Run the workstation

Start with the simulator. You can inspect individual trades, compare a model with
cash and holding, and practice an order without an Alpaca account. **Live orders
are disabled. Authorized capital is $0.** The workstation never starts a trading
session when it opens.

## Run a daily backtest

Install the three locked Python environments, establish the package contexts
and build [Nexus](../README.md#verify-a-checkout). Use one private state
directory per running instance. From the repository root, run

```sh
umask 077
uv run signal-foundry --state var/desk serve --nexus --port 8765
```

1. Open [Daily backtests](http://127.0.0.1:8765/nexus). The default synthetic
   dataset exercises the workflow. For an approved local historical export,
   restart with `--bundles /absolute/path/to/bundles` before `serve`.
   Choose the dataset and verify the benchmark. The first symbol is selected
   if the previous one is unavailable. The simulator excludes it from trading.
2. Choose a model and a strategy. Expand the sections for dates, trading
   costs, risk limits and validation settings. The configuration box shows
   every value. If a forest exceeds the worker budget, **Use 24 trees**
   prepares a different configuration. The failed attempt stays in the queue.
3. Select **Validate configuration**. Check the dates, symbols and warnings.
   Select **Run simulation** once. Inspect the completed job for fold
   diagnostics, costs, holdings, sensitivity and uncertainty.
4. Open [Daily leaderboard](http://127.0.0.1:8765/nexus#leaders).
   **Show comparison** filters to one group. **Use settings** replaces your
   draft with a saved model's configuration. Review and validate it again
   before submitting a new run.

The visible leaderboard checks the job index every five seconds. It reads
the newest eight successful reports on a change or on **Recheck evidence**.
It ranks by cumulative net return within one data snapshot, calendar, code
build, package environment and set of non-model settings. Repeated fits
with the same configuration must agree. Ties share a rank. A model that
stayed flat has no rank. The addressable job history remains in the queue.

The cash reference earns zero. The unranked passive basket buys equal weights
of the non-benchmark names present on the initial decision date. The same
simulator applies the execution lag, participation limit, carry and trading
costs. The basket exits with the matched group. It skips active rebalancing and
model target controls, so its risk can differ. Older jobs can lack this series.
The gap to holding uses percentage points over the entire period. The 5% column
counts individual sessions. A four-year gain of 5% would be a different result.

## Replay a session

Prepare a local [minute plan and its checksummed CSVs](intraday.md#run-on-your-own-data).
Keep them in a private directory. Replace the example path and ticker below
with a plan and one symbol it contains. Stop the first server or use another
port and state directory.

```sh
umask 077
plan=/absolute/path/to/study.json
uv run signal-foundry --state var/replay --minute-study "$plan" study
uv run signal-foundry --state var/replay --minute-study "$plan" backtest --symbol BAC
uv run signal-foundry --state var/replay --minute-study "$plan" serve --nexus --port 8765
```

Open [Intraday backtests](http://127.0.0.1:8765/nexus#backtests).
Choose a ticker and select **Run backtest** to recompute the saved artifact.
The five model buttons use the same price path. **First trade** jumps to an
entry. **Resume** advances the replay every five seconds. Use the speed control,
slider or **Next fill** to move through the history. **Final results** shows
the complete daily breakdown, training-only calibration, gross and net results
and the effect of doubling costs at the same fills.

The clock counts simulated market minutes and skips nights. A model can
stay idle because an order would be too large, it ran out of order slots,
or the entry condition never fired. A missing entry has no trade P&L.
Open profit marks the position at the current minute open after the entry
charge. The exit charge applies on sale. The leaderboard uses only marks
through the displayed minute. Daily returns use that morning's simulated
equity, including uninvested cash and prior gains or losses. Changing the
selected row never changes a strategy, position size or broker setting.

If a digest, plan or build changed, preserve the original files and state
together. Use a fresh state directory and rerun the study. A gap, impossible
exit or unreconciled balance blocks the comparison. The [return study](return-study.md)
explains what the sample can and cannot show.

## Watch one account

The default [Portfolio view](http://127.0.0.1:8765/nexus#portfolio) is
disconnected. With no credentials, stay in historical replay. A connected
display contains private financial information. Only use a trusted Mac and
a dedicated account. Keep the server on loopback. Do not use screen sharing,
proxies, shared browsers or accounts with other automated clients.

For read-only inspection, select the matching **macOS Keychain** service.
Each service uses two generic password entries, with account fields
`api-key-id` and `api-secret-key`. The secret values go only in Keychain.
Use separate [Alpaca credentials](https://docs.alpaca.markets/us/docs/authentication)
for paper and live. Never paste them into a web form, environment variable,
issue, terminal command or chat.

| Mode | Keychain service | Trading host for reads |
| --- | --- | --- |
| alpaca-paper | com.signal-foundry.alpaca-paper | paper-api.alpaca.markets |
| alpaca-live | com.signal-foundry.alpaca-live | api.alpaca.markets |

Run **one** of the following in an interactive terminal. The prompt expects
the corresponding broker account number. Input is hidden. Do not enter a key.

```sh
uv run signal-foundry --state var/watch-paper serve --nexus --monitor-account alpaca-paper
uv run signal-foundry --state var/watch-live serve --nexus --monitor-account alpaca-live
```

Keep the terminal open. Go to **Portfolio**. The server binds one account
for the process. It rejects combining the monitor with paper order controls.
For a one-time terminal check, `uv run signal-foundry --state var/inspect inspect-live`
reads the live account without opening a trading path.

- The clock starts with the first fill of the current New York date. It
  includes time between trades. An empty day has no start time.
- The view shows positions, quantity, broker marks, realized and open P&L,
  and a cumulative total. It matches same-day purchases to sales first in,
  first out. A partial sale can close pieces of several purchases.
  Monitor P&L is gross of fees and taxes. Broker statements govern.
- While visible, the view requests a snapshot every five seconds, with at most
  one poll in flight. A slow broker can extend that interval. The display
  invalidates stale data after ten seconds. Use **Pause updates** or close
  the tab to stop polling. Stop the server with Control-C.
- A carried holding, unsupported activity, ambiguous fill order, changing
  position quantities or incomplete history can make the result unknowable.
  The monitor limits reads to four pages of 100 fills. At 400 or more it
  withholds the calculation. Check the broker directly whenever data is
  stale, missing or inconsistent. Never interpret a blank as a zero.

The account monitor issues reads only. A local stop cannot cancel an
outstanding broker order or flatten a position. See [Alpaca account
activities](https://docs.alpaca.markets/us/docs/account-activities) for fill
semantics and [paper operations](paper-operations.md) for the separate,
explicitly qualified paper workflow.

## Practice one order

This terminal exercise starts with an empty local book and a fictional
venue. It needs no broker configuration. Use a new private directory for
each attempt. The example below covers a purchase and a sale.

```sh
umask 077
state=$(mktemp -d)
uv run signal-foundry --state "$state" drill begin --scenario filled
uv run signal-foundry --state "$state" drill confirm
uv run signal-foundry --state "$state" drill reconcile
uv run signal-foundry --state "$state" drill confirm
uv run signal-foundry --state "$state" drill reconcile
uv run signal-foundry --state "$state" drill status
uv run signal-foundry --state "$state" drill stop
uv run signal-foundry --state "$state" drill audit
```

Run one line at a time. On each **confirm**, check for **SIMULATION ONLY**,
verify the side, symbol, one share and limit, then type the exact displayed
challenge within 45 seconds. An empty answer cancels that request. A second
order needs its own confirmation and a reconciled first order. A stop
prevents further submissions. Preserve the directory to inspect its audit.

For fault practice use `lost-ack`, `partial`, `rejected` or `outage` in a fresh
directory. After an uncertain result, inspect status and reconcile the
original order. Never resubmit to see whether the first attempt filled.
Stop the drill and inspect its audit if it cannot reconcile.

## Check readiness

Open **Capital review** with a configured study or paper profile, or run

```sh
uv run signal-foundry --state var/replay --minute-study "$plan" capital-review
```

The report checks the preserved seventeen-item inventory. Only evidence
the build can verify can count. A simulated result, a broker login, the drill
and a target hit grant no permission. A prospective paper campaign alone
requires at least 42 calendar days, 30 scheduled sessions and 20 reconciled
flat dates. Independent research, operational and account reviews still
apply. No release mandate ships in this build. There is no enable switch.

Read [the decision](adr/0006-manual-capital-review.md), [security boundaries](../SECURITY.md)
and [FINRA's day-trading risk disclosure](https://www.finra.org/rules-guidance/rulebooks/finra-rules/2270)
before interpreting any performance result. Do not use this development
build to risk capital.
