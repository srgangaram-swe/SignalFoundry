# ADR 0005. Separate a historical fill, a quote check and an order

Proposed in [#24](https://github.com/srgangaram-swe/SignalFoundry/issues/24).
Extends [bounded paper operations](0003-bounded-paper-operations.md) and
[minute research](0004-minute-research.md). No imported code or lock changes.

## Decision

Produce the rehearsal when fitting an offline study or training on locally
acquired history. Store the ledger with the model, calendar, source hashes
and code identity in `minute-study-result-2`. Use a distinct
`GET /api/v1/paper/rehearsal` and CLI `rehearsal` to read the saved ledger.
The small status response still fits the worker pipe. The separately
validated ledger contains up to five instruments, two runs per instrument,
and 500 closed trades per run. Nexus checks the artifact, session count,
symbol order and rule pairs before drawing it. Replays have no network
adapter, account, order identifier, private path or eligibility field that
can grant authority. A forecast remains separate from both rules.

Centralize directional targets and order sizing. For replay, use one
independent book per rule and symbol, an indicative open after a processing
minute, and a cash target at the closing buffer. Stage a sale only when a
long position exists. Halt on a missing observation while invested, a blocked
exit or a loss limit. Report the remaining position without inventing a
liquidation. In paper mode check the real, possibly fractional holding,
available cash, buying power and aggregate exposure at the quoted price.
Preserve at least one exit slot per position before a buy. Partial fills
and rejected orders can exhaust those slots. A budget cannot ensure a fill.

Use the existing local action endpoint for `preflight`. Each click starts
one bounded worker. It verifies the configured paper account and consumes
a request budget for the broker and market reads. It records an expiring
observation but never writes a decision, order, baseline or qualification.
Preflight allows a warning about outstanding orders. A cycle must reconcile
them first. A decision never consumes the saved check. Both need an open
session, a fresh quote and a contiguous completed window. Default HTTPS
authority is GET. Only an enabled decision worker can POST a claimed intent.
Only an enabled cancellation worker can DELETE a specific paper order.
Local stop still has a separate endpoint and needs no transport.

Account binding also uses the GET-only worker. Accept the account number
only through a hidden Terminal prompt. Compare digests in the worker.
Require a disabled, unbound profile, unrestricted flat account and empty
order list. Publish a new disabled profile using an owner-only temporary
file, a no-replacement hard link and directory sync. Account numbers have
limited entropy. Treat even digests as private. Failed publication requires
inspection before retrying. Replacing the original profile in place would
break the journal binding. Accepting account data in the browser would
widen the secret boundary.

## Resources and tradeoffs

For B regular bars, M scheduled test minutes, window W and T simulated
trades per rule, indexing and the rolling sum take O(B + M + T) time on
average and O(B + W + T) additional space per symbol. Gaps clear the
window. The number of books per symbol is fixed. We retain at most 20,000
regular bars per instrument, 366 session dates and 1,000 order slots.
The slower reference intentionally scans each eligible window in O(MW)
time. It reconstructs signed cash flows independently. The browser draws
one closed-trade series at a time and paginates the ledger. The paper
summary projects ten recent intents without broker or client identifiers.

Reusing the original research backtest would mix a different gap policy,
timing and unconstrained position history into an operations question.
Treating an observed quote as a standing authorization would allow a stale
account, market or limit check to drive a later order. The extra worker and
artifact checks cost time. They keep the two failures separate.

## Recovery and evidence

| Failure | Response | Check |
| --- | --- | --- |
| Changed source, mismatched report or missing bar | Reject the read or disclose the gap. Preserve unresolved inventory | [Replay tests](../../tests/test_rule_replay.py) |
| Bad binding, unexpected write, partial fill or exhausted budget | No new authority. Reserve exit capacity and reconcile | [Paper tests](../../tests/test_paper_readiness.py) |
| Incorrect signed costs or stale chart | Refuse mismatched evidence. Reset cursor on selection | [Independent accounting](../../tests/test_rehearsal_evidence.py), [browser test](../../apps/nexus/e2e/trading.spec.ts) |

Regenerate the server schema, TypeScript bindings, validators and UI together.
A new code digest creates a separate offline journal automatically. Use a
fresh paper root for the new identity. Never migrate an unresolved intent
by starting over. Stop and reconcile with the original verified version,
preserve its journal and owner files, and restore matching code, contracts
and assets together. The [reference results](../trading-desk.md) cover
software behavior on a short history. Strategy qualification, broker
access and independent review are separate obligations.
