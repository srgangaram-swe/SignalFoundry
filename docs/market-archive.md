# Keep the history a collector actually saw

A corrected price can change a backtest. Keep both versions and ask what the
collector knew at the decision time. A gap stays visible until a verified file
covers it. A rate of zero is a recorded observation.

This is a local storage API. It opens no connection to a data provider, starts
no job and has no trading authority. Use a separate file outside the repository.
It does not update a frozen study, a campaign ledger or another archive.

## One candle, two answers

![The 11:00 close was 103 at 14:00 and 97 from 14:10 onward. Replaying the original file leaves it at 97.](evidence/archive/timeline.png)

The three files in this example contain six invented hourly candles. The
first file leaves three gaps. The second fills two and corrects the 11:00
close. Even one millisecond before that correction arrived, a historical
query still returns 103. The third file fills the last gap. Replaying the
first file at 14:30 leaves both versions in receipt order.

The [recorded cutoffs](evidence/archive/outcomes.json) include each source
digest and the missing hours. The [test case](evidence/archive/collect.py)
queries the archive after each commit, closes the connections and checks
those answers again after all files have arrived. A later file cannot move
the correction into the earlier answer.

## Connect a collector

Create a dedicated file once inside an existing owner-only directory (0700).
After each successful, authorized fetch, retain the original bytes and metadata
privately, verify the checksum, decode the file and call `ingest` before recording
collection success. A collector restarting after interruption can use
`MarketArchive.resume(path)`. Readers open the existing file with
`MarketArchive(path)`. The example uses
invented bytes and asserts both sides of a correction.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from signal_foundry.trading.market_archive import HOUR_MS, MarketArchive, Series

series = Series("binance", "perp-1h", "BTCUSDT")
start = 1_704_067_200_000
end = start + 2 * HOUR_MS

with TemporaryDirectory() as folder:
    path = Path(folder).resolve() / "observations.sqlite"
    archive = MarketArchive.create(path)
    for received, raw in [(end, b"10 15 8 12"), (end + 1, b"10 15 8 13")]:
        rows = [(start, tuple(raw.decode("ascii").split()))]
        archive.ingest(
            series, rows, sha256=sha256(raw).hexdigest(), fetched_ms=received
        )

    reopened = MarketArchive(path)
    assert reopened.read(series, start, end, as_of_ms=end)[0].values[-1] == "12"
    assert reopened.read(series, start, end, as_of_ms=end + 1)[0].values[-1] == "13"
    assert reopened.missing(series, start, end, as_of_ms=end) == (start + HOUR_MS,)
    assert len(reopened.history(series, start, as_of_ms=end + 1)) == 2
```

One batch represents one series in one source file. Keep the exact request,
provider, permissions, original byte digest, publication evidence, clock,
instrument mapping and decoder version with that file. Pass the lowercase
SHA-256 of the bytes, never a URL or credentials. The caller verifies the
digest against the source and is responsible for an accurate receipt time.
A digest alone proves neither permission nor the age of a file.

## Row contract

Each row is a pair of an integer event time and a tuple of plain decimal strings.
Use UTC milliseconds from 2000 through 2099 for all times. Convert provider units
explicitly. Preserve the original precision. Do not pass binary floats. The archive
preserves exact decimal values, removing insignificant zeroes. A field permits
up to 24 integer and 18 fractional digits. Optional fields go last. A funding
rate alone may use scientific notation such as `1.2E-7`. The mantissa follows
the same digit limits. The exponent has at most two digits and absolute
value at most 24. The expanded value must fit exactly, without rounding.

| Provider | Kind | Instrument example | Event | Fields in order |
| --- | --- | --- | --- | --- |
| binance | spot-1h or spot-1d | BTCUSDT | UTC candle start | Open, high, low, close, base volume, quote volume, optional trade count |
| binance | perp-1h | BTCUSDT or ETHUSDT | UTC hour start | Open, high, low, close, optional trade count |
| binance | funding | BTCUSDT or ETHUSDT | Actual payment time | Interval in whole hours, signed fraction for that interval |
| alpaca | quote | BTC/USD | Quote time | Bid, ask, optionally both sizes in base units |
| fred | bill-1d | DTB3 | UTC midnight on observation date | Signed annual percentage rate |

Price units are quote currency per base unit. Keep USD and USDT separate.
A candle start is inclusive. The full hour or UTC day must have ended by the
receipt. Funding and bill events must not be later than receipt. For quotes
only, the venue clock can lead the receipt clock by up to 2,000 ms. Both
timestamps are retained. A quote is unavailable before the later timestamp.
This allowance concerns storage only and grants no execution permission.
Event time describes the measurement. Publication may come later.
Use the time the complete verified input was available as `fetched_ms`.
A downloaded historical file does not establish earlier availability. Preserve
the actual first receipt of a quote when batching. Do not assign an earlier
time to the rest of a batch. When several rows become known at different times,
submit separate immutable input units with their own receipts and digests.

`read` uses an inclusive start, exclusive stop and inclusive event and receipt
cutoffs. Both read paths check the source receipt of every returned observation.
A missing receipt, inconsistent clock or out-of-range batch count fails the read.
Replays also check the original receipt against the latest event in the
batch. A receipt dated in the future fails even when both stored clocks
agree. Check the system clock before assuming corruption.
`history` shows all source versions of one event in receipt order. Different
files may confirm the same value. An as-of query uses the latest eligible
receipt even when older files were loaded later. Freeze a separate study input
and manifest before evaluation. Backfilling genuine earlier receipts can change
the contents of this growing database.

### When the source clock is finer than a millisecond

Keep the exact original timestamps and the source bytes. This API accepts
whole milliseconds only. For an explicitly labeled millisecond view, an
adapter can round a quote stamp and its receipt **up**, and a decision
cutoff **down**. A quote first seen at 14:10:00.000001 then becomes visible
no earlier than 14:10:00.001. A decision at 14:10:00.000999 still cannot
see it. Check clock skew on the original times before rounding.

Use integer time units. For a positive nanosecond count t, the ceiling in
milliseconds is (t + 999999) // 1000000. Round each time once. If the
source provides a truncated interval, start from its latest possible
instant for availability. Count every conversion, label the precision
and keep any distinct quotes that collide in the original store. Do not
merge them or use an ambiguous price for a decision. The storage
allowance for clock differences never makes a future quote executable.

This projection applies to time only. Keep aligned candle starts exact
and reject any loss of precision in prices, rates and quantities.

## Gaps, duplicates and recovery

- Query `missing` over aligned, fully closed candle windows, including both
  ends of the period of interest. Reacquire only authorized gaps or replay
  verified local files. Check again at the new receipt cutoff. The result
  cannot distinguish outages, listings, halts and absent downloads. It cannot
  infer a schedule for quotes, funding or business-day rates.
- Identical timestamps with identical fields in one file count once.
  Contradictory rows reject the entire file. Replaying one digest checks the
  stored rows and returns its original receipt with `replay=True`. After a
  correction, replaying the old file cannot demote the correction. A return
  to an older value requires a newly identified source with its own receipt.
  If the provider republishes identical bytes, the archive cannot distinguish
  that event from a retry. Preserve the separate retrieval log. A different
  digest at the same event and receipt time is ambiguous and rejects the whole
  batch. Preserve both sources for reconciliation. Never invent a tie-break time.
- Each operation opens a short connection. Validation precedes the writer
  lock. A failed transaction rolls back. On `ArchiveError` keep the source,
  mark collection incomplete and check the underlying cause. An input iterator
  failure propagates before writing. After a busy writer clears, replay the
  same bytes and original receipt. No automatic retries or silent truncation.
- A missing or replaced file, damaged archive, unexpected schema or failed
  creation needs inspection. Keep the original and any SQLite recovery files
  together. Never remove a journal manually. Only use `resume` with a known
  collector file after other writers stop. If SQLite explicitly requests
  rollback, `resume` lets SQLite recover and then checks the schema, database
  and foreign keys. This may scan the archive. Replay the retained input to
  resolve a missing acknowledgment.
  If recovery fails, rebuild in a fresh private location from originals and
  compare receipt counts, gaps and versions before switching readers.
  Never reuse a running campaign's storage. Disable this writer to roll back.
- Keep data and diagnostics private and respect each provider's storage and
  redistribution terms. This file is unencrypted. A trusted local owner controls
  its contents. Directory and file checks cannot prevent malicious changes by
  that owner. Verify original hashes independently for research.

## How rollback is guarded

With an existing rollback journal, a writer first checks the private file
identities and the [SQLite header](https://www.sqlite.org/fileformat.html#the_database_header).
An isolated Python child reads 100 bytes with a five-second timeout to avoid
[disrupting another connection's locks](https://sqlite.org/howtocorrupt.html#posix_advisory_locks_canceled_by_a_separate_thread_doing_close_).
An unreadable header, different application ID or unsupported version stops
the write before recovery. Ordinary readers never request a writable open.

The header identifies the format. It cannot authenticate the file or prove
that a journal belongs with it. Another file with matching identifiers may
be rolled back before schema checks can reject it. If origin or integrity is
in doubt, isolate the entire directory and rebuild from verified sources.
Keep the default rollback journal mode on a local filesystem. Point readers
only at this archive. On an unrelated database configured for write-ahead
logging, [SQLite may create auxiliary files](https://www.sqlite.org/wal.html#read_only_databases)
even on a read-only open. This archive does not support that mode. Do not
swap files, change SQLite settings or share the directory with another
application.

## Resource limits and checks

A batch has at most 10,000 input rows, duplicates included. Read at most
10,000 events or versions per request and check at most 10,000 candle slots.
Partition larger acquisitions into independently hashed units with their
original provenance. The SQLite busy timeout is 250 ms. Ingest uses indexed
inserts and memory proportional to the batch. Replay compares a sorted batch
to indexed archived rows. Reads scan the revisions in the selected window.
Storage grows with retained source observations. Budget disk space separately
and keep collection out of order and exit paths.

Run `python -m pytest tests/test_market_archive.py` in the locked root environment.
The tests use invented records, concurrent locks, failed commits, an abrupt
writer exit, a foreign journal, late corrections and exact cutoff boundaries.

To check the figure from the repository root, use the locked application
environment for the first two commands. Use the
[plotting environment](crypto-study.md#recreate-the-figure) for the last
one. The [renderer](evidence/archive/render.py) verifies the digest of the
recorded outcomes. A change to the collector or module changes the source
hashes and needs review.

    scratch=$(mktemp -d)
    python -m docs.evidence.archive.collect > "$scratch/outcomes.json"
    cmp "$scratch/outcomes.json" docs/evidence/archive/outcomes.json
    python -I docs/evidence/archive/render.py "$scratch/timeline.png"
