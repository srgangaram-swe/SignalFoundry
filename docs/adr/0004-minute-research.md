# ADR 0004. Keep minute forecasts outside the order path

Proposed in [#20](https://github.com/srgangaram-swe/SignalFoundry/issues/20).
Extends [ADR 0003](0003-bounded-paper-operations.md) at the root boundary.
The two imported trees, locks, strategy candidates and rubric stay unchanged.

## Decision

Share the calculation across two explicit launch modes. A process started
with `--minute-study` reads an operator-selected plan and adjacent files. A
process started with `--paper-config` reads acquired histories and may query
the fixed paper and data hosts. The default process does neither. Launch
options are mutually exclusive. Switching modes requires a restart.

Both paths use the existing bounded worker and a typed journal. We retain
the `/api/v1/paper` status and action contract so one client can check mode,
feed, times and results. `workbench` is a nullable projection. The new
`offline-study` environment accepts only `train`. The parent checks the
mode, then the child reloads the configuration and verifies its digest before
dispatch. Offline input never constructs a broker. Regenerate the API and
client contracts and rebuild Nexus together. Older closed-enum clients must
upgrade before connecting to the new server.

An offline journal lives under `minute-studies/<plan digest>/<code digest>`
inside the selected state root. A paper journal retains its campaign binding.
A second fit must reproduce the exact artifact identity. Reports bind each
instrument, model, dataset, calendar, configuration and root Python source.
The browser sees bounded aggregates and at most ten recent test dates per
symbol. Full artifacts and raw data remain private. Hashes detect drift.
They do not establish data quality or prevent the owner replacing both the
bytes and the record.

## Why separate the forecast?

Adding a third candidate to the frozen comparison would change its selection
problem. We instead fix one baseline and one model in advance, score earlier
dates by expanding validation, then score the reserved dates once. Current
quotes may produce an informational preview of a paper fit. The order path
still computes only momentum or mean reversion. It rechecks qualification,
account, price, time, risk and stop status independently. No command imports
a fit as a trading decision. Model artifacts use validated JSON. Loading a
result never deserializes executable model objects.

## Cost and limits

For one instrument let B count bars, S scheduled windows, W lookback minutes,
D sessions and N training examples. Indexing takes O(B). Window checks take
O(S × W). Refitting on growing prefixes takes O(D × N) work without copying
a triangular training matrix. Retained memory is O(B + S + D + W). Instruments
run sequentially. Limits include five instruments, 20,000 bars each, W ≤ 120,
D ≤ 366, one ordinary operation at a time and a 30-second worker deadline.
Emergency stop has its own admission. For larger studies, partition data by a
new preregistered design and measure it separately.

The [worked example](../intraday.md) reports all three results and the
short sample. We have no evidence here about current holdings, trading
capacity, borrow, contemporaneous membership, corporate-action completeness
or execution quality. A successful replay cannot close the prospective
paper or live evidence requirements.

## Failure and rollback

Treat a changed input, unreadable page, calendar mismatch or unknown order as
a hard failure. Keep the last successful observation timestamp visible. Never
turn a failed request into an implicit retry. Stop, cancel and reconcile any
active paper campaign with its matching trusted version before upgrading.
Retain its state. For offline research, stop the server and restart without
the study flag. To roll back, restore the matching UI, schema and server as a
unit. Retain the original plan and journal. Reinitializing a stopped campaign
under a different identity would destroy the evidence trail.
