# Security boundary

This repository supports local research, explicitly configured paper trading
and a separate, opt-in, read-only account monitor.
It has no authority to place a live order. Do not put provider or broker credentials
in browser forms, committed configuration, URLs or logs. Use the operating-system
credential store through a bounded, explicitly authorized process when needed.

Assembly tooling accepts reviewed local mirrors and source-generated preservation
ledgers. Hashes establish integrity, not the trustworthiness or ownership of code.
The complete source scanner and pinned security gates remain necessary. Root Git
commands have deadlines and combined stdout/stderr ceilings, disable hooks and
replacement/lazy-fetch behavior, and do not inherit credential environment variables.
Input JSON rejects nonregular files, symlinks, oversized payloads, duplicate keys
and nonstandard numeric constants. Context publication requires a trusted local
parent directory and cooperating writers; it is not an adversarial multi-user
filesystem sandbox.

The owner's determination resolves only the four exact historical missing-license
findings named in the current provenance record. Other license, secret, raw-data,
symlink and object-corruption findings still fail closed. Historical records are
not falsified or removed.

The service image has a [separate license decision](docs/qualification.md#license-review).
It covers only the 27 named findings in the internal build and test image.
The verifier checks the package inventories, SPDX declarations, notices and
file hashes. Any change requires review. No image publication, vulnerability
exception or change to the imported history follows from that decision.

Root CI is read-only, uses full-SHA Action pins and separate package environments.
Source credentialed publication workflows remain inert below package prefixes.
Dependency audit results are time-dependent; passing audits do not prove that all
code, Actions, native libraries or future resolutions are safe.

## Local control plane

The [control-plane boundary](docs/control-plane.md#security-boundary-and-remote-exposure)
and [ADR 0001](docs/adr/0001-isolated-research-control-plane.md) define its authority.
Browser requests cannot select executables, imports, provider URLs, filesystem
paths or credentials. Explicit paper actions are available only when the
operator supplies a local paper configuration; see the
[paper authority decision](docs/adr/0003-bounded-paper-operations.md). Fixed worker commands run without inherited
secrets, with bounded output, CPU/wall time, threads, descriptors and sampled RSS.
The process boundary contains a native crash; it is not an untrusted-code sandbox.

The [minute research decision](docs/adr/0004-minute-research.md) defines two
exclusive launch modes. In offline mode a trusted operator selects a local plan.
The browser can request a fit, with no authority to select a file or contact
a broker. In paper mode, training uses acquired local artifacts. A preview
reads the paper clock and current data and never submits an order. The server
retains the last successful snapshot with its timestamp. Check the timestamp
before interpreting it. A stale snapshot cannot authorize submission.

Historical news has one additional allowlisted GET path on the data host.
Only the CLI can request it on an unbound, disabled historical plan. See
[the data rules](docs/paper-operations.md#collect-headlines-for-research).
Treat the response, including every link and headline, as untrusted data.
Keep it in the private journal. No model, renderer or account service may
use a news link as an instruction or fetch a URL from an article.

The [trading desk](docs/adr/0005-rule-rehearsal.md) reads a saved
simulation through a separate GET. It never dispatches a broker operation.
Account binding requires an interactive Terminal and a new private output
file. Only a digest of the independently entered account number crosses
the local worker pipe. Treat digests as private identifiers. A check can
fail even when the credentials work, for example if the account has
working orders. Never publish a probe response or pass keys in a command.

The [market watch](docs/paper-operations.md#watch-the-market-without-order-permission)
uses only a disabled, bound paper profile. Its single batch per data type is
limited to the configured symbols and feed. A watch cannot run alongside an
order session on the same journal. Missing, stale and one-sided quotes
cannot become order inputs. A successful feed check cannot authorize a
decision. The last eligible trade can be much older than a current quote.
An account can change between REST reads. Verify directly with the broker
before acting on any external activity.

Keep the watch local. The market-status command projects saved prices and
timestamps without calling Keychain. This limits which fields appear.
A process with general shell access as the owner may have other
permissions. Do not give an untrusted client the owner account, credentials,
configuration or journal. The five-second admission limit is per journal.
Separate programs and state roots can share a provider quota. Pause before
other checks. Never open another profile to work around a limit or a stop.

Transport defaults to GET. A disabled profile cannot submit or cancel.
An enabled profile scopes POST to a single decision worker and DELETE to a
separate cancellation worker. Checks cannot inherit either permission.
The local stop remains independent of broker access. No control here
revokes requests already in flight or prevents the operator from using
credentials outside this application.

Only an unclaimed paper intent can cross the submission transport. The
request must reproduce the saved symbol, direction, quantity, price and
client ID. SQLite records the single dispatch attempt before the HTTP body
is sent. A lost reply cannot trigger an automatic retry. A stop can still
race bytes already in flight. Reconcile against the dedicated paper account.

Keep the state roots, account digests, broker replies, vendor files, private
plans and model artifacts outside version control. Access requires a trusted
single-user machine. Retain the previous release and its journal until open
paper orders have been stopped, checked and reconciled. A change to the
control-plane Python sources changes the identity bound to a paper campaign.

## Account reads and manual capital review

[ADR 0006](docs/adr/0006-manual-capital-review.md) defines the boundary.
The default server has no monitor. An operator can select one paper or live
account at launch and enter its account number on a private terminal. Only
the digest crosses the process boundary. The browser cannot supply a host,
account number, credential, approval or order. The server holds the digest
for the process and caches the current private snapshot briefly in memory.
Anyone able to read that loopback service might see positions and profit.
Use a trusted single-user device. End the process when you finish.

The live reader uses a distinct Keychain namespace, fixed TLS hosts, a
closed list of GET paths, time and byte limits, and no cross-host fallback.
A broker key can carry privileges beyond what the reader uses. Keep it
private. A read-only application cannot constrain another client's use of
the same key. A clock change, delayed fill, broker correction or concurrent
trade can defeat a snapshot. Use the broker as the source of truth. Neither
a paper stop nor a drill stop cancels orders in a broker account.

The live dispatch class requires an exact, current release mandate at both
construction and transmission. The shipped set is empty. There is no browser,
file, environment setting or CLI to add one. The terminal drill uses separate
local SQLite stores for intent and venue. A one-time confirmation binds the
account, instrument, side, quantity, limit, expiration and authority. Recorded
claims precede dispatch. Stops, altered records and unresolved attempts block
further submissions. The journal detects inconsistencies without protecting
against a privileged attacker who can replace the program and rewrite storage.
Preserve the original build and journal for reconciliation after any outage.

Rolling analysis accepts only a known symbol and artifact identifier with
an offline profile. The isolated worker rechecks the study and minute
digests, enforces a common clock and uses a fixed set of learners. No model
files, arbitrary imports or broker session come from the client. The parent
checks the report identity and reprices the trades. Reject a mismatch and
retain the original directory for investigation. Optional native libraries
share the worker's trust boundary. Use only the reviewed locked versions.

The daily and minute reports contain private derived market information.
Keep those reports local. Public examples contain only reviewed aggregates,
hashes and synthetic fixtures. Never submit broker payloads, individual
quotes, screenshots of a connected account or local state in a bug report.

## Offline comparison and incident rehearsal

An operator can select a [stock study](docs/policy-lab.md) and a
[timing study](docs/frequency-study.md) at startup. Each gets one plan
and an optional read-only archive. These modes exclude paper profiles
and account monitors. The browser sends an empty JSON object for a
refit. The two routes share one comparison slot. The numerical process receives an
allowlist of settings without account authority. It checks the study
identity and the digest of each input before use. The parent checks the
build, requested dates and symbols, fit limits, dollar arithmetic and
the identities of matched purchases. A missing price can invalidate a
method. A failed contract invalidates the report.

Read archives from private directories only. The loader checks the
file's SHA-256 against its name, applies a 4 MiB limit, validates the
reports and ensures the startup panel is present. Stock history allows
96 blocks across up to eight periods. Timing history allows twelve
blocks. The checks reject overlaps within an archive and changes of
worker, data source, backend or symbol order. A local user who replaces
both the file and its configured name can still substitute data. Verify
the evidence against its original receipts before relying on it.

The local response includes simulated prices, symbols, dates and results.
Treat it as private under the data license. Keep panels in owner-only
directories. Never share an authenticated provider response, an unreviewed
model or an account snapshot. The optional scoring step runs separately
with pinned model bytes and no credentials. The runner accepts numerical
records only. A checksum cannot establish the quality or origin of an
operator-supplied file. Closing the page cannot recall a running fit.

The [paper drill](docs/paper-drill.md) uses temporary databases, a local
venue and two restricted workers. No API route starts it. The socket
and subprocess guard catches mistakes in trusted code. It cannot contain
a malicious interpreter or a compromised local dependency.

## Separate crypto paper CLI

[ADR 0007](docs/adr/0007-unattended-crypto-paper.md) permits unattended
simulated spot orders only after separate campaign approval. It adds no
browser route, live credentials or live order host. Starting budgets are
$500 at most for weekly and $1,000 at most for daily Bitcoin. Reinvested
gains can make exposure larger. The drawdown setting triggers an exit
attempt and cannot guarantee a fill.

One trusted Mac login owns the approval, installed code and private ledger.
The caller's name is self-reported. Neither the local lock nor the source
digest authenticates an operator or excludes a second computer. Keep one
writer per account and do not run the stock desk against the same account.
Treat account digests, order IDs, pricing archives, receipts and approvals
as private. Keep the original environment intact through recovery.

Order requests use only the paper host. The quote host and daily history
archive receive no trading authority. A missing reply leaves exposure
uncertain. An exit request, freeze, process timeout or stale local status
cannot establish a flat account. Follow the
[reconciliation steps](docs/crypto-paper.md#when-an-exit-stalls) before
attempting recovery. Never copy an old ledger over a newer one.

## Threats and remaining limitations

| Threat | Enforced boundary | Residual limit |
| --- | --- | --- |
| Cross-site access to a local research service | Exact Host/Origin, fetch-site checks, explicit JSON client header, no CORS | Other local processes are not authenticated |
| Malformed or excessive work | Strict finite contracts, bounded bodies/depth, worker/HTTP/queue/retention ceilings | Resource sampling can overshoot |
| Path or command injection | Operator-selected non-symlink bundle root, content IDs, fixed executable vectors, no shell | The trusted owner can replace local source/executables |
| Duplicate, cancelled or interrupted publication | Idempotency, serialized transitions, transactional SQLite artifact/hash/audit, restart failure | Local durability is not distributed consensus |
| Accidental disclosure | Bounded projections, no secret fields, sanitized errors and source logs | The operator can see dataset IDs, instrument metadata and simulated prices |

The supported launcher binds only 127.0.0.1, with one process and proxy-header trust
disabled. Do not expose it through forwarding or a reverse proxy. Remote access
needs a new reviewed authentication, authorization, TLS and deployment design;
there is no supported insecure opt-out switch. A completed job never authorizes
paper routing, live orders or a larger risk budget.

Report a suspected vulnerability privately using GitHub's private vulnerability
reporting when enabled. Never put exploit credentials, sensitive data or proprietary
material in a public issue. No security reporting channel authorizes access to
accounts, external services or live funds.
