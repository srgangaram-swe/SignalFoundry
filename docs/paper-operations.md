# Intraday paper operations

Signal Foundry can explicitly acquire Alpaca intraday history, evaluate two frozen
hypotheses, verify the preserved AlphaForge qualification rubric, and operate a
bounded paper account through the CLI and Nexus. Default launch has no paper
configuration. Live orders remain disabled. No qualified strategy or prospective
campaign is supplied by this release. The diagnostic report always says `NO_GO`.
For historical training with no account or keys, start with the
[offline minute study](intraday.md). These two modes cannot share a server.

For a test without credentials, run the [offline recovery drill](paper-drill.md).
It checks partial fills, a missing receipt, restart and reconciliation in
a disposable directory. It adds no sessions to your paper campaign.

## Setup and account binding

Prepare the root and AlphaForge locked environments as described in the README.
Use a dedicated Alpaca **paper** account with no positions or working orders.
Create two generic-password items in macOS Keychain Access, with service
`com.signal-foundry.alpaca-paper` and account labels `api-key-id` and
`api-secret-key`. Enter values through Keychain Access, not a shell argument,
repository file, browser form or chat. Broker environment variables are refused.
The worker reads these two items with a five-second credential lookup deadline.

Use a fresh private directory. Leave `enabled` false. The example below
uses AAPL, MSFT and SPY. To check one-share sizing for BAC, F and T,
use [the other disabled example](../configs/paper-observation.example.json)
instead and substitute those symbols throughout. Pick a plan before
acquiring history. Neither example has passed strategy qualification.

```bash
umask 077
mkdir -p var
checks=$(mktemp -d var/paper-checks.XXXXXXXX)
cp configs/paper.example.json "$checks/config.json"
chmod 600 "$checks/config.json"
probe_profile() {
  uv run signal-foundry --paper-config "$checks/config.json" \
    --paper-state "$checks/probe" paper "$@"
}
probe_profile initialize
probe_profile probe
```

With no keys, stop after `initialize`. Use the [offline desk](trading-desk.md)
for inspection. The first `probe` checks restrictions and the exchange clock.
Expect an account mismatch against the example's all-zero digest. Keep the
returned digest private. In a real Terminal, open your Alpaca **paper**
dashboard and find the account number. Run this in the same shell.

```bash
probe_profile bind --file "$checks/bound.json"
```

Enter the paper account number at the hidden prompt. Never enter an API
key there. The worker compares a digest with the number from a fresh
[account read](https://docs.alpaca.markets/us/reference/getaccount-1).
It refuses restrictions, positions, working orders, stale clock data,
noninteractive input and existing output paths. Success creates a new
0600 profile with the matching account ID digest. Submission and cancellation
remain disabled. Keep the unbound profile and journal together.

Use a **new** journal for the bound account. Save the directory name
printed below so you can restore `checks` in another shell.

```bash
printf '%s\n' "$checks"
paper() {
  uv run signal-foundry --paper-config "$checks/bound.json" \
    --paper-state "$checks/observation" paper "$@"
}
paper initialize
paper probe
paper status
```

Start the controls at [Paper controls](http://127.0.0.1:8765/nexus#intraday)
with the same paths. Opening the page only reads local state. If port 8765
is occupied, add `--port 8783` after `--nexus` and use that port in the URL.

```bash
uv run signal-foundry --paper-config "$checks/bound.json" \
  --paper-state "$checks/observation" serve --nexus
```

### Watch the market without order permission

Start the bound, disabled server above and open
[Market watch](http://127.0.0.1:8765/nexus#market). Opening the tab reads
local state. **Check once** reads the account and positions, open orders,
[latest quotes](https://docs.alpaca.markets/us/reference/stocklatestquotes-1),
[latest eligible trades](https://docs.alpaca.markets/us/reference/stocklatesttrades-1)
and exchange clock. The worker makes six GET requests for the whole list.
It cannot submit, replace or cancel an order. It refuses a restricted or
different account, an open position or order, an enabled configuration or
a stopped journal. A model and a complete window of bars are unnecessary.

Read the status beside each symbol before using the bid and ask. The last
eligible trade has its own timestamp. It can predate the quote by hours
and can differ from the official close. A bid or ask without a positive
price and size cannot establish a two-sided market. Check the instrument,
the feed and both timestamps. The spread in basis points is 10,000 times
the ask minus the bid, divided by their midpoint. The display withholds
that calculation outside a fresh, two-sided regular-session observation.
Even a fresh quote does not promise a fill.

**Watch for 15 min** starts one read immediately and waits five seconds
after each completed response. Pause to finish early. A hidden tab, leaving
the page, a closed exchange or a failed response ends the watch. An in-flight
GET can still finish in the worker. From the start of a new read, the
previous prices are historical and the spread is unavailable. That stays
true if the read fails, you leave the view or you try again. Nexus waits
for a verified observation with a higher read count. It still checks the
trading session and the age of both sides. No background service restarts
the watch.

The CLI works with the same bound profile. Run these in the setup shell.

```bash
paper market
paper market-status
```

The first command contacts Alpaca. The second returns only saved market
data, the stale-price limit and stop state. For a local assistant, share
only the status output needed for the task. Do not hand over credentials,
the state directory, a general shell or write access. Keep prices private
under the provider agreement. To block future checks and new decisions
for this journal, choose **Emergency stop** or run `paper stop`. This is
permanent for the journal. It cannot recall bytes already sent, cancel
an order or flatten an account. Check the broker directly if the local
app cannot verify the account. Never launch another profile to bypass a stop.

The existing POST /api/v1/paper action accepts `{"operation":"market"}`.
A symbol, endpoint or alternate feed is refused. GET /api/v1/paper
includes the cached view under desk.market. A pending or failed attempt,
the stopped flag or an expired timestamp makes a previous sample historical.
The operation uses the paper worker lock and existing 30-second deadline.
One read costs O(n) time and space for three to five symbols, excluding the
bounded account checks. The private journal reserves attempts before
Keychain access, at most one per five seconds and 5,000 per journal. The
existing 100 requests per minute and storage caps still apply. Preserve a
full journal with its matching release. To roll back the feature, stop
the viewer and reopen earlier evidence only with its original build.

IEX covers a single exchange. A missing bar can break a forecast window
even when the consolidated feed reports trades. [Alpaca's data guide](https://docs.alpaca.markets/us/docs/market-data-faq)
distinguishes delayed SIP history from current SIP access. Keep separate
profiles and journals for each feed. Never use historical SIP access as
proof that a current SIP quote is available.

### Check the rule before a session

Choose **Check rule and limits**, or use the command below after stopping
the web server with Control-C. A check can run without a trained model. Use a
regular session later than the study interval. With the example window the
first opportunity is 09:50 Eastern, once 20 complete minutes are available.

```bash
paper preflight --symbol AAPL
```

This reads the bound account, open orders, exchange clock, calendar,
[completed minute bars](https://docs.alpaca.markets/us/reference/stockbars)
and [latest quote](https://docs.alpaca.markets/us/reference/stocklatestquotesingle-1).
Inspect the held and target shares, estimated value, spread, open orders
and size warnings. The quote must still be fresh when the check finishes.
An expired snapshot is historical. No check records an intent, supplies a
qualification decision or changes an order. The decision path checks the
account, risk and prices again. The last ten local intents appear separately.
An unknown fill stays unknown until reconciliation.

#### A fresh quote and a blocked rule check

A bid and an ask can both be current even when the last 20 one-minute
bars include a gap. The rule needs consecutive bars with positive volume
through the last completed minute of the regular session. The window length
comes from your frozen plan. A short window, a late final bar or a minute
change during the check can all stop it. The message keeps the symbol and
feed you actually checked, even if you change the selector. It preserves
the worker's reason and hides the previous rule result. Check manually
after another minute closes. If gaps persist, check your feed coverage.
The client never fills missing minutes or switches feeds to obtain a pass.

**Market watch** reports the spread relative to the bid-ask midpoint.
**Check rule and limits** uses the bid as the denominator for its own quote
and limit. These observations can also come from different times. A blocked
rule check leaves the separate market observation subject to its own expiry.

### Acquire the planned history

```bash
paper acquire --symbol AAPL
paper acquire --symbol MSFT
paper acquire --symbol SPY
paper research
```

Replace the example symbols with every member of the frozen plan. Acquisitions
are cache-first with immutable raw provider pages, normalized minute bars,
retrieval/plan/config/feed identities and official exchange calendars. Histories
must end before acquisition; holidays and early closes come from the provider.
Provider inclusive endpoints are converted to the internal half-open interval;
implicit current-day symbol remapping is disabled (`asof=-`).
Only regular-session bars enter diagnostics. At most five pages/20,000 bars per
symbol are accepted; a longer interval is refused, never silently truncated.
The 366-day plan ceiling is not a promise to acquire a year within that row budget.

IEX is a single-exchange feed, not consolidated SIP. Entitlements determine
availability. Raw current-vintage bars do not prove historical revision,
corporate-action or point-in-time universe completeness: all three flags remain
false. Provider data stays private under the state root. No additional Nasdaq
bootstrap request is needed for this paper adapter.

### Collect headlines for research

Run the following commands with a new private state directory and an
unbound, disabled profile. Use a finished interval of at most 31 days and
the all-zero account digest. The authority to read the feed comes from
the existing paper data credentials. The plan fixes the symbols and times.

```bash
uv run signal-foundry --paper-config var/history.json --paper-state var/news paper initialize
uv run signal-foundry --paper-config var/history.json --paper-state var/news paper headlines
```

The second command requests [historical articles](https://docs.alpaca.markets/us/reference/news-3)
in order of update time. It returns a private manifest identity. It asks
for up to 24 pages of 50 articles, omits full content and follows no
article links. A failed page, duplicate ID or repeated token leaves the
download incomplete. Select a shorter interval in a new journal if the
source exceeds the budget. After a successful read, rerunning the command
verifies the cached manifest and pages without contacting Alpaca. A
complete response with zero articles says little about feed coverage.
Never interpret an unavailable feed as a neutral sentiment reading.

Historical data may contain only the latest revision. For the offline
study, wait five minutes beyond the later of the publication and update
times before using a headline. Record source, model version, update time,
delay and coverage separately. This precaution cannot reconstruct earlier
article versions or the original delivery time. Keep raw pages private
under your data agreement. The order worker cannot use these records as
authorization. A stop prevents further collection in that journal.
See the [offline event format and scoring rules](policy-lab.md#news-and-sentiment)
before preparing a separate research panel.

## Train and preview without submitting

After acquisition, use the same state root. The first command reads verified
local artifacts. The second asks Alpaca for a fresh observation.

```bash
paper train
paper preview --symbol AAPL
paper status
```

The [five-minute study](intraday.md#how-to-check-one-prediction) needs at least
four full sessions before the split and one after it. Its per-symbol fit,
bars, calendar, costs, split, input hashes and code identity stay in the
private journal and artifacts. Use `paper train` again to verify the replay.
The historical study never consults the current quote. `paper research` still
evaluates the two original rules separately.

Run `preview` during a later open session after a complete rolling window.
For a 20-minute window starting at 09:30 Eastern, the first scheduled preview
is 09:50, followed by 09:56 and 10:02. The observation reports its time,
predicted return, cost hurdle and whether it falls on the study schedule.
A reading between scheduled minutes is outside the measured comparison.
The most recent successful reading stays visible with its timestamp. It
does not update itself or become a trading instruction. A stale clock,
missing bar, zero volume, wide spread, stale quote or minute rollover blocks
the observation. Check the clock, feed entitlement and full window first.
Never substitute an old quote to make a check pass.

`probe`, `bind`, `preflight`, `acquire` and `preview` use read-only broker calls. A successful
check shows what that account could read at that instant. Neither a forecast
nor a profitable simulation can qualify, start or change a paper strategy.
Alpaca's [paper trading guide](https://docs.alpaca.markets/us/docs/paper-trading)
explains the differences between simulated and real fills.

## Research and qualification

The [desk rehearsal](trading-desk.md) runs with `train`. It tests each
rule separately with a processing delay, capped order count and an early
exit window. The older `paper research` comparison below has a different
execution convention. Keep the two sets of results separate.

The momentum and mean-reversion candidates compare the last completed close with
a rolling window mean. Replay executes a signal at the **next** minute open,
charges configured costs on both sides, resets across gaps/session boundaries,
and evaluates 1×, 2× and 3× cost stress. Gap liquidation at the preceding close is
an explicit diagnostic assumption, not proof of an executable fill. Replay is
O(bars), with O(days + window) retained state.

Results are daily USD P&L per one share, with cash and intraday buy-and-hold
baselines; they are not portfolio returns. Selection uses only dates before the
frozen split, with untouched dates retained for assessment. Seeded 500-replicate,
five-day moving-block bootstrap and two-candidate Bonferroni adjustment expose
uncertainty. A 20-date minimum is an engineering sample floor, not a power analysis.
No signal result automatically grants paper qualification.

Obtain an independently reviewed source qualification decision from actual
research. Keep its evidence private. Each evidence document must bind
`plan_identity`, `config_identity`, `evidence_kind` and `evidence_class: "measured"`,
plus the actual measurement, inputs, method and limitations. Fixture evidence
cannot qualify. Import each document explicitly:

```bash
paper import-evidence --file var/reviewed-evidence.json
paper show-artifact --artifact <returned-sha256>
```

Import only preserves content; it does not verify scientific truth. Do not relabel
synthetic results as measured evidence. Place `qualification.json` (mode 0600) in
the campaign root with exactly these envelope fields:

```text
config_identity: SHA-256 of the frozen validated configuration
code_identity: code identity recorded at initialization
valid_until: aware UTC timestamp, after now and at most 30 days after decided_at
decision:
  candidate_id: momentum or mean_reversion, matching the configuration
  plan_hash: frozen Plan identity
  rubric_identity: standard_paper_rubric().identity from preserved AlphaForge
  decided_at: aware UTC timestamp, no later than now
  criteria: all eight source criteria, each with name, observed and evidence
    evidence: [{kind, identifier, content_hash: imported artifact SHA-256}]
```

The unchanged source rubric requires net return over baseline ≥0, adjusted p-value
≤0.05, stress downside net return ≥0, zero insolvent stress paths, maximum drawdown
≥−0.25, top-name concentration ≤0.35, capacity utilization ≤1 and uncertainty lower
bound ≥0, with its original required evidence families. The root worker recomputes
it and calls the original paper authorization contract. Caller `verdict`/`passed`
flags are ignored. Any missing, expired, mismatched or rejected evidence refuses
submission. Verified dossier versions are preserved immutably on renewal.

## Operate, inspect and stop

The observation profile above cannot run a submission campaign. The
following commands describe an independently reviewed campaign only.
Use a separate frozen configuration and journal, with approved limits
and a matching dossier. Changing the enabled flag, candidate, plan,
limits, account or source code invalidates an existing binding. Define
`paper` again with the approved paths. Enabling the profile alone gives
no permission to start. Never edit a running configuration in place.

```bash
paper qualify
paper start
paper cycle --symbol AAPL
paper run --cycles 10
paper reconcile
paper audit --after 0 --limit 100 > var/private-audit-page.json
paper record-session
paper campaign
```

`start` records the baseline for a dedicated flat paper account. `run` explicitly performs 1–390
minute iterations across the frozen symbols, never a daemon or automatic startup.
An overrun, error or interrupt persists a stop; uncertain orders are not retried.
Normal completion returns to the operator. Begin only after the full causal
feature window is available in the current regular session. No overnight or
extended-hours decisions are supported; targets become flat in the final ten
minutes, but limit-order nonfill can leave exposure that requires operator action.

To use the same service from Nexus:

```bash
uv run signal-foundry --paper-config var/approved-campaign.json \
  --paper-state var/paper-campaign serve --nexus
```

Open [Intraday](http://127.0.0.1:8765/nexus#intraday). The panel shows the
latest connection check, acquisition progress, model errors, cost stress,
last preview, feed, limits, blockers, last reconciled
cash/equity/positions, observation count and private artifact identity. It exposes
bounded actions and a universe selector; configuration paths, raw history,
credentials and order quantities never come from the browser. Refresh explicitly
while a CLI session runs. Emergency stop has one reserved browser and HTTP admission, so ordinary request
saturation cannot consume its slot. A second concurrent stop remains bounded.
The exact stop route retains all origin/header/body checks.

```bash
paper stop
paper cancel
paper reconcile
```

Stop is permanent for the state root and prevents future admission. It cannot
recall an in-flight request. Cancel stops first, checks the account, and requests
cancellation only when both saved and broker identities agree. It does **not**
flatten positions. Inspect the
paper broker, resolve remaining inventory, then reconcile and archive. Never reset
an account or erase an unknown intent to manufacture clean evidence.

The loss limit uses the higher of initial equity and the last reconciled
equity carried into the New York date. Missing observations between snapshots
can hide intraday losses. This guard cannot cap actual losses. A changed
external order, stale snapshot, unsupported fill correction or unexplained
cash movement requires investigation. Never retry an uncertain submission.

Each submission must match its saved DAY limit order byte for byte after
canonical JSON encoding. Its deadline is the earliest of the verified
qualification expiry, minute rollover, close cutoff, quote expiry and
15-second account snapshot limit. After TLS connects, the transport consumes
the intent once in SQLite and checks time and stop again before sending.
Expiry or a network failure can leave an unresolved intent. Reconcile it.
Order replacement has no separate approval path and is refused over HTTPS.

`audit` exports ordered private pages with event and parent hashes. Continue from
`next_after`; retain exports under ignored private storage and do not publish raw
account/audit contents.

`record-session` requires current broker time, official close plus one minute,
reconciliation and no working orders; one immutable observation per actual date.
`campaign` shows every missing scheduled date and remaining overnight inventory.
The gate requires at least 42 calendar days, 30 scheduled market sessions and 20
reconciled flat observations; these are necessary, not sufficient. Independent
review, baseline and capital checklist remain separate unmet obligations.

## Bounds and failure handling

| Boundary | Limit / response |
| --- | --- |
| HTTPS | Fixed paper/data hosts; no redirects, proxies, compression or retries |
| Worker | 30 seconds parent deadline, 25 seconds transport budget, ≤32 requests |
| Request rate | ≤100/minute persisted across restarts; clock rollback refuses |
| Input | ≤4 MiB provider response/artifact; bounded strict JSON and Decimal strings |
| Exposure | Whole-share target; supported fractional partial-fill residuals retained; long/flat only |
| Limits | ≤10,000 USD gross, ≤1,000 USD loss ceiling; lower configured values apply |
| Orders | 1–1,000 total intents per journal, default 100. A buy reserves one exit per open symbol, including the new position. Partial fills can require more slots |
| Freshness | Clock ≤5 seconds; quotes ≤configured 1–30 seconds; account ≤15 seconds at dispatch |
| Journal | 64 MiB, 100,000 events with stop reserve; 256 artifacts / 512 MiB |

The per-order cap applies to sales too. A share bought below the cap can
rise above it before the planned exit. A reserved order slot cannot fix
that. If the exit fails, stop the session and inspect orders, positions
and fills directly with the broker. Preserve the journal and reconcile
any exposure before proceeding. Do not mark a blocked sale as closed,
raise the cap or retry blindly. A stop alone cannot liquidate a position.

`submission_unknown` preserves ambiguous intent; locate it at the broker and
reconcile, never resubmit. `account_divergence`, `external_order` and
`order_divergence` require accounting investigation. `stale_quote`,
`feature_freshness`, `feature_gap`, `admission_expired` and `market_session` block
stale/cross-session decisions. `provider_auth` requires local credential/account
repair; provider errors do not reflect response bodies. `paper_identity` requires
a new explicitly reviewed root. `paper_capacity` requires stopping and archiving,
not pruning audit history. Private file permissions and checksums detect accidental
corruption; a malicious machine owner is outside this trust boundary.

Cash accounting uses cumulative fill quantity × average price and a one-cent
tolerance. Terminal orders are cached; late corrections, fees, dividends, funding
and other external activity cause conservative breaks instead of silent balance
adjustments. REST snapshots are not atomic. This implementation has no streaming
fill ledger, corporate-action accounting or realistic queue and impact model.
The separate [account monitor](operator-workstation.md#watch-one-account)
can reconstruct supported same-day trades for display only. Paper fills do
not establish live liquidity, capacity or profitability.

## Evidence and outstanding work

See [software validation](paper-validation.md), [the architecture decision](adr/0003-bounded-paper-operations.md)
and [source preservation](nexus-parity.md). Issues #7–#12 retain their empirical
acceptance criteria. Implementation #13 does not close those obligations.

Before risking capital, obtain licensed current point-in-time data and symbol/
corporate-action history; preregister a small economic hypothesis family; require
untouched net performance after realistic spread, fees, impact and selection-bias
correction; conduct the prospective paper campaign and incident rehearsals; then
have independent risk/account-policy review and a new explicit owner decision on
bounded capital. Failure at any evidence gate means no deployment. More code or
an attractive backtest cannot supply favorable odds without that evidence.
