# A purchase should stay visible during settlement

Before a purchase settles, the ledger shows an order waiting. Afterwards,
it shows the holding. The old report could show neither. It read holdings
before settlement, closed that connection and then read orders after the
writer committed.

![The old reader mixed records in 13 of 24 forced schedules. The new reader returned one complete state in all 24.](snapshot.png)

## How to read the figure

Each row uses a fresh invented campaign and a real SQLite database. A second
thread runs the writer immediately before the numbered query, then the
reader continues. We compare the entire report at a fixed clock time with
the reports before and after the step. The schedules deliberately target
possible races. The counts measure these cases only. They cannot estimate
how often an operator would see a race.

| Query | [Separate reads](parent.json) | [One snapshot](current.json) |
| ---: | --- | --- |
| 1 | Campaign | Campaign |
| 2 | State | Recheck campaign and pin the snapshot |
| 3 | Latest decision | State |
| 4 | Waiting order | Latest decision |
| 5 | Latest decision again | Waiting order |
| 6 | Missing order details | Count missing orders and check result labels |

A writer finishing before query 2 can change the answer. After that point
the new reader sees its original snapshot. The test enables write-ahead
logging so the writer can finish while the reader is still open. The
application keeps its original journal settings. With a rollback journal,
a writer may have to wait until the reader releases its lock.

A separate test replaces the campaign between opening the ledger and
requesting the report. The parent answered with the old identity and the
successor's state. The new reader refused. Other tests cover stale readers,
permission changes, malformed numbers, a missing state, an unknown result,
failed reads, lock release and the normal command output. The archive age
is sampled separately. The test uses no credentials, live feeds, notifications
or broker client.

## What the read costs

Counting missing orders takes one scan of the orders table. The reader
holds only a count, one pending ticket, one decision and one account state.
It does not load a list proportional to the number of missing orders.
A request can wait up to the configured ten-second SQLite busy timeout
per connection. A scan, scheduling and storage can add time.

| Absent orders | Reader | Median ms | p95 ms | Range ms | Traced Python peak, bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Separate | 1.30 | 2.63 | 0.93 to 11.78 | 11,742 |
| 1 | Snapshot | 0.98 | 2.44 | 0.77 to 5.66 | 15,868 |
| 10,000 | Separate | 210.52 | 396.73 | 109.91 to 514.73 | 9,569,892 |
| 10,000 | Snapshot | 4.10 | 65.21 | 2.33 to 73.33 | 15,764 |

The [parent samples](parent-times.json) and [snapshot samples](current-times.json)
come from a shared Apple M4 Mac while the application tests were running.
Each size used three warmups, 31 timed reads of the status function on a
retained reader, then one separately traced call. The p95 is the 30th
sorted sample. The peak excludes native SQLite memory. The small case used
more traced memory with validation. The larger case repeats a fictional
absent order under distinct IDs to stress the scan. It does not represent
a typical campaign. Load varied, so these numbers describe this run only.

## Reproduce the checks

Use the [locked development environment](../../../CONTRIBUTING.md) and a
clean checkout containing this change. The collector uses temporary
directories. It writes JSON to standard output. The original reader is
[pinned here](https://github.com/srgangaram-swe/SignalFoundry/commit/18b2d5e69def11b7dfb119506033ccda51d129d5).
Use a new scratch folder outside the checkout for the comparison.

    set -eu
    root=$(pwd)
    scratch=$(mktemp -d)
    base=18b2d5e69def11b7dfb119506033ccda51d129d5
    python="$root/.venv/bin/python"
    mkdir "$scratch/old"
    git archive "$base" signal_foundry foundry_build tests pyproject.toml > "$scratch/base.tar"
    tar -xf "$scratch/base.tar" -C "$scratch/old"
    mkdir -p "$scratch/old/docs/evidence/status"
    cp tests/crypto_status_scenarios.py "$scratch/old/tests/"
    cp docs/evidence/status/collect.py "$scratch/old/docs/evidence/status/"
    "$python" -m pytest -q tests/test_crypto_status_snapshot.py tests/test_readme_results.py
    "$python" -m docs.evidence.status.collect > "$scratch/current.json"
    "$python" -m docs.evidence.status.collect --timing > "$scratch/current-times.json"
    (
        cd "$scratch/old"
        "$python" -m docs.evidence.status.collect > "$scratch/parent.json"
        "$python" -m docs.evidence.status.collect --timing > "$scratch/parent-times.json"
    )
    printf '%s\n' "$scratch"

Compare the outcome rows, stale-reader result and module hashes with the
published files. A later change to the reader or fixtures changes their
hashes. Machine details and timings vary. No random split is involved.
The [collector](collect.py) uses the
[same scheduled writer](../../../tests/crypto_status_scenarios.py) as the
[regression tests](../../../tests/test_crypto_status_snapshot.py).

To draw the reviewed outcomes, use the separate
[documentation environment](../../crypto-study.md#recreate-the-figure).
The [plot script](render.py) verifies both input digests and requires a
new destination.

    python -I docs/evidence/status/render.py "$scratch/snapshot.png"

Keep the ledger and its immediate folder private to the owner. Status checks
the path at open and again before returning. These checks cannot defend a
machine against a hostile process running as that same user. See the
[operator guide](../../crypto-paper.md#what-status-can-tell-you) for
recovery and the limits of a local observation.
