"""Reconstruct six invented candles at fixed cutoffs in a disposable archive."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from signal_foundry.trading import market_archive as storage

HOUR = storage.HOUR_MS
MINUTE = 60_000
START = 1_704_096_000_000  # 08:00 UTC on January 1, 2024.
STOP = START + 6 * HOUR
SERIES = storage.Series("binance", "perp-1h", "DEMOUSDT")
ORIGINAL = ((1, 101), (3, 103), (4, 106))
CORRECTION = ((0, 102), (2, 104), (3, 97))
LAST = ((5, 105),)
STEPS = (
    (0, ORIGINAL),
    (10, CORRECTION),
    (20, LAST),
    (30, ORIGINAL),
)


def write(archive, minute, changes):
    # Hash a whole invented file, including event times, before decoding it.
    payload = "".join(
        f"{START + hour * HOUR},100,111,94,{close}\n" for hour, close in changes
    ).encode("ascii")
    rows = []
    for line in payload.decode("ascii").splitlines():
        when, *fields = line.split(",")
        rows.append((int(when), tuple(fields)))
    return archive.ingest(
        SERIES,
        rows,
        sha256=sha256(payload).hexdigest(),
        fetched_ms=STOP + minute * MINUTE,
    )


def at(reader, cutoff):
    rows = reader.read(SERIES, START, STOP, as_of_ms=cutoff)
    visible = {row.event_ms: row for row in rows}
    gaps = reader.missing(SERIES, START, STOP, as_of_ms=cutoff)
    changed = reader.history(SERIES, START + 3 * HOUR, as_of_ms=cutoff)
    values, versions = [], []
    for event in range(START, STOP, HOUR):
        row = visible.get(event)
        values.append(None if row is None else int(row.values[3]))
        versions.append(None if row is None else row.fetched_ms)
    return {
        "as_of_ms": cutoff,
        "close": values,
        "receipt_ms": versions,
        "missing_ms": list(gaps),
        "versions_at_1100": [int(row.values[3]) for row in changed],
    }


def collect():
    with TemporaryDirectory() as directory:
        file = Path(directory).resolve() / "demo.sqlite"
        writer = storage.MarketArchive.create(file)
        timeline, receipts = [], []
        for minute, updates in STEPS:
            receipt = write(writer, minute, updates)
            receipts.append(
                {
                    "attempt_ms": STOP + minute * MINUTE,
                    "first_receipt_ms": receipt.fetched_ms,
                    "file_sha256": receipt.sha256,
                    "rows": receipt.rows,
                    "replay": receipt.replay,
                }
            )
            timeline.append(at(writer, STOP + minute * MINUTE))

        # Query all cutoffs again after every correction and replay is on disk.
        reader = storage.MarketArchive(file)
        recovered = [at(reader, item["as_of_ms"]) for item in timeline]
        if timeline != recovered:
            raise ValueError("A later file rewrote an earlier answer")
        before = at(reader, STOP + 10 * MINUTE - 1)
        if before["close"] != [None, 101, None, 103, 106, None]:
            raise ValueError("Correction visible before receipt")
        return {
            "kind": "invented candles, real local SQLite transaction results",
            "module_sha256": sha256(Path(storage.__file__).read_bytes()).hexdigest(),
            "harness_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "event_ms": list(range(START, STOP, HOUR)),
            "attempts": receipts,
            "before_correction": before,
            "cutoffs": recovered,
            "matched_original_queries": True,
        }


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, sort_keys=True))
