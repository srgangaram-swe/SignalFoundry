"""Private, append-only receipts and observations from verified market files.

No downloads, account access or implicit creation on restart. All times are UTC
milliseconds. Both event and receipt must be known by a cutoff. The caller
keeps the original bytes and verifies their rights, checksum and retrieval clock.
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from signal_foundry.boundary import FoundryError, private_directory

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
MAX_ROWS = 10_000
_CANDLES = {"spot-1h": HOUR_MS, "spot-1d": DAY_MS, "perp-1h": HOUR_MS}
_NUMBER = re.compile(r"-?[0-9]{1,24}(?:\.[0-9]{1,18})?")
_RATE = re.compile(r"[+-]?[0-9]{1,24}(?:\.[0-9]{1,18})?[eE]([+-]?[0-9]{1,2})")
_QUOTE_LEAD_MS = 2_000
_DIGEST = re.compile(r"[0-9a-f]{64}")
_APP = 0x53464D41
_VERSION = 1
# Keep the acquisition clock in the key. An equal-time conflict must never
# choose a winner by insertion order. All queries start with a stream and time.
_SCHEMA = (
    """CREATE TABLE batch(
    stream TEXT NOT NULL, digest TEXT NOT NULL, fetched INTEGER NOT NULL,
    samples INTEGER NOT NULL,
    PRIMARY KEY(stream, digest)
) STRICT, WITHOUT ROWID""",
    """CREATE TABLE observation(
    stream TEXT NOT NULL, event INTEGER NOT NULL, fetched INTEGER NOT NULL,
    digest TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(stream, event, fetched),
    FOREIGN KEY(stream, digest) REFERENCES batch(stream, digest)
) STRICT, WITHOUT ROWID""",
    "CREATE INDEX receipt ON observation(stream, digest)",
)


class ArchiveError(ValueError):
    """Invalid input, ambiguous history or unavailable private storage."""


def _require(ok: object, message: str) -> None:
    if not ok:
        raise ArchiveError(message)


@dataclass(frozen=True, slots=True)
class Series:
    """One explicit feed. Units and field order are fixed by its kind."""

    provider: str
    kind: str
    instrument: str

    def __post_init__(self) -> None:
        for part in (self.provider, self.kind, self.instrument):
            _require(type(part) is str and len(part) <= 24, "Invalid feed name.")
        if self.kind in _CANDLES or self.kind == "funding":
            valid = self.provider == "binance" and bool(
                re.fullmatch(r"[A-Z0-9]{1,16}USDT", self.instrument)
            )
        elif self.kind == "quote":
            valid = self.provider == "alpaca" and bool(
                re.fullmatch(r"[A-Z0-9]{1,16}/USD", self.instrument)
            )
        else:
            valid = (self.provider, self.kind, self.instrument) == (
                "fred",
                "bill-1d",
                "DTB3",
            )
        _require(valid, "Unsupported market series.")

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.kind}:{self.instrument}"


@dataclass(frozen=True, slots=True)
class Receipt:
    """The original receipt is returned even when its bytes are replayed."""

    sha256: str
    fetched_ms: int
    rows: int
    replay: bool


@dataclass(frozen=True, slots=True)
class Observation:
    """Exact decimal fields and the source of this particular version."""

    event_ms: int
    values: tuple[str, ...]
    fetched_ms: int
    sha256: str


def _clock(value: int) -> None:
    # Cover 2000 through 2099. Reject seconds, microseconds and bool.
    _require(
        type(value) is int and 946_684_800_000 <= value < 4_102_444_800_000,
        "Expected UTC milliseconds.",
    )


def _decimal(value: str) -> str:
    _require(type(value) is str and _NUMBER.fullmatch(value), "Invalid decimal.")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    # Use a fixed representation without rounding to the ambient decimal context.
    number = Decimal(value)
    return format(number, "f") if number else "0"


def _rate(value: str) -> str:
    """Bound expansion before conversion. Never round a small payment to zero."""
    _require(type(value) is str and len(value) <= 48, "Invalid funding field.")
    scientific = _RATE.fullmatch(value)
    if scientific is None:
        return _decimal(value)
    _require(abs(int(scientific[1])) <= 24, "Invalid funding exponent.")
    text = format(Decimal(value), "f")
    return _decimal(text.rstrip("0").rstrip(".") if "." in text else text)


def _received(fetched: int) -> None:
    _clock(fetched)
    _require(fetched <= time.time_ns() // 1_000_000, "Receipt is in the future.")


def _check_event(kind: str, at: int, fetched: int) -> None:
    _clock(at)
    period = _CANDLES.get(kind, 0)
    lead = _QUOTE_LEAD_MS if kind == "quote" else 0
    _require(at + period <= fetched + lead, "Future event or unfinished candle.")


def _payload(kind: str, at: int, fetched: int, fields: tuple[str, ...]) -> str:
    _check_event(kind, at, fetched)
    period = _CANDLES.get(kind, 0)
    _require(type(fields) is tuple and 1 <= len(fields) <= 7, "Invalid row width.")
    values = tuple(
        _rate(field) if kind == "funding" and i == 1 else _decimal(field)
        for i, field in enumerate(fields)
    )
    numbers = tuple(map(Decimal, values))
    if period:
        width = 4 if kind == "perp-1h" else 6
        _require(at % period == 0, "Unaligned candle.")
        _require(len(values) in (width, width + 1), "Invalid candle width.")
        opened, high, low, close = numbers[:4]
        _require(
            0 < low <= min(opened, close) <= max(opened, close) <= high,
            "Invalid candle range.",
        )
        _require(all(n >= 0 for n in numbers[4:]), "Negative volume or trade count.")
        if len(values) > width:
            _require(values[-1].isdigit(), "Invalid trade count.")
    elif kind == "quote":
        _require(
            len(values) in (2, 4) and 0 < numbers[0] <= numbers[1],
            "Invalid bid or ask.",
        )
        _require(all(n >= 0 for n in numbers[2:]), "Negative quote size.")
    elif kind == "funding":
        _require(
            len(values) == 2 and values[0].isdigit() and 1 <= numbers[0] <= 24,
            "Invalid funding interval or rate.",
        )
    else:
        _require(
            len(values) == 1 and at % DAY_MS == 0, "Invalid daily bill observation."
        )
    return " ".join(values)


def _prepare(
    series: Series, rows: Iterable[tuple[int, tuple[str, ...]]], fetched: int
) -> dict[int, str]:
    _require(isinstance(rows, Iterable), "Expected a batch of rows.")
    records: dict[int, str] = {}
    for count, row in enumerate(rows, 1):
        _require(count <= MAX_ROWS, "Too many observations in one batch.")
        _require(type(row) is tuple and len(row) == 2, "Invalid observation.")
        event, fields = row
        payload = _payload(series.kind, event, fetched, fields)
        _require(
            records.setdefault(event, payload) == payload, "Conflicting event in batch."
        )
    _require(records, "Empty batch.")
    return records


def _private_parent(path: Path) -> None:
    _require(".." not in path.parts, "Invalid storage path.")
    try:
        parent = private_directory(path.parent).lstat()
    except (FoundryError, OSError) as exc:
        raise ArchiveError("Need an existing private directory.") from exc
    _require(
        stat.S_ISDIR(parent.st_mode)
        and not parent.st_mode & 0o077
        and parent.st_uid == os.getuid(),
        "Use an owner-only directory.",
    )


def _file_id(path: Path) -> tuple[int, int]:
    _private_parent(path)
    try:
        info = path.lstat()
    except OSError as exc:
        raise ArchiveError("Cannot find the archive.") from exc
    _require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & 0o077
        and info.st_nlink == 1,
        "Use a private regular file without additional links.",
    )
    return info.st_dev, info.st_ino


# Never open and close a raw database descriptor in a process that might
# hold SQLite POSIX locks on it. See SQLite's "How To Corrupt" section 2.2.
_HEADER = """\
import os, stat, sys
fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
info = os.fstat(fd)
if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or info.st_uid != os.getuid() or info.st_mode & 0o077
        or (info.st_dev, info.st_ino) != tuple(map(int, sys.argv[2:]))):
    sys.exit(1)
sys.stdout.buffer.write(os.read(fd, 100))
"""


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ArchiveError("Cannot inspect recovery files.") from exc
    return True


def _before_rollback(path: Path, identity: tuple[int, int]) -> None:
    """Screen the main file before SQLite may roll back an existing journal."""
    journal = path.with_name(path.name + "-journal")
    if not _present(journal):
        return
    sidecar = _file_id(journal)
    args = [sys.executable, "-ISB", "-c", _HEADER, str(path), *map(str, identity)]
    try:
        header = subprocess.run(
            args,
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ArchiveError("Could not verify the recovery header.") from exc
    # SQLite file header. Only our rollback-journal format may be recovered.
    _require(
        len(header) == 100
        and header[:16] == b"SQLite format 3\0"
        and header[18:20] == b"\x01\x01"
        and int.from_bytes(header[60:64], "big") == _VERSION
        and int.from_bytes(header[68:72], "big") == _APP
        and _file_id(path) == identity
        and _file_id(journal) == sidecar,
        "Unexpected archive, version or journal before recovery.",
    )


@contextmanager
def _transaction(
    path: Path, identity: tuple[int, int], *, write: bool
) -> Iterator[sqlite3.Connection]:
    """Own one short transaction. Closing on error rolls back all changes."""
    _require(_file_id(path) == identity, "Archive replaced.")
    if write:
        _before_rollback(path, identity)
    mode = "rw" if write else "ro"
    try:
        with closing(
            sqlite3.connect(
                f"{path.as_uri()}?mode={mode}", uri=True, timeout=0.25, autocommit=True
            )
        ) as db:
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4096)
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN")
            yield db
            _require(_file_id(path) == identity, "Archive replaced during use.")
            db.execute("COMMIT")
    except sqlite3.IntegrityError as exc:
        raise ArchiveError("Receipt conflicts with stored observations.") from exc
    except sqlite3.Error as exc:
        raise ArchiveError("Archive unavailable. Keep the input for recovery.") from exc


def _schema(db: sqlite3.Connection) -> None:
    metadata = db.execute("PRAGMA application_id").fetchone()
    version = db.execute("PRAGMA user_version").fetchone()
    definitions = db.execute(
        "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL LIMIT 4"
    )
    _require(
        metadata == (_APP,)
        and version == (_VERSION,)
        and {row[0] for row in definitions} == set(_SCHEMA),
        "Unexpected archive or schema version.",
    )


class MarketArchive:
    """Existing private SQLite archive. No connection survives an operation."""

    def __init__(self, path: Path) -> None:
        self._path = path.absolute()
        self._identity = _file_id(self._path)
        with _transaction(self._path, self._identity, write=False) as db:
            _schema(db)

    @classmethod
    def resume(cls, path: Path) -> MarketArchive:
        """Open an existing collector archive after a possible interrupted write.

        Only SQLite's explicit rollback request permits a write-capable open.
        Never create a file, unlink a journal or retry a busy or damaged database.
        """
        path = path.absolute()
        identity = _file_id(path)
        try:
            return cls(path)
        except ArchiveError as error:
            cause = error.__cause__
            if not isinstance(cause, sqlite3.Error) or (
                getattr(cause, "sqlite_errorcode", None)
                != sqlite3.SQLITE_READONLY_ROLLBACK
            ):
                raise
        _file_id(path.with_name(path.name + "-journal"))
        # SQLite performs its own recovery before the first transaction.
        with _transaction(path, identity, write=True) as db:
            _schema(db)
            _require(
                db.execute("PRAGMA quick_check(1)").fetchone() == ("ok",)
                and db.execute("PRAGMA foreign_key_check").fetchone() is None,
                "Recovered archive failed validation.",
            )
        return cls(path)

    @classmethod
    def create(cls, path: Path) -> MarketArchive:
        """Create exactly one new file. Never truncate or adopt another database."""
        path = path.absolute()
        _private_parent(path)
        _require(
            not any(
                _present(path.with_name(path.name + suffix))
                for suffix in ("-journal", "-wal", "-shm")
            ),
            "Existing recovery files. Keep them with their archive.",
        )
        try:
            path.touch(mode=0o600, exist_ok=False)
        except OSError as exc:
            raise ArchiveError("Cannot create a new archive here.") from exc
        with _transaction(path, _file_id(path), write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute(f"PRAGMA application_id={_APP}")
            db.execute(f"PRAGMA user_version={_VERSION}")
            _schema(db)
        return cls(path)

    def ingest(
        self,
        series: Series,
        rows: Iterable[tuple[int, tuple[str, ...]]],
        *,
        sha256: str,
        fetched_ms: int,
    ) -> Receipt:
        """Atomically store one validated batch of at most MAX_ROWS observations.

        A replay must decode to the same records. Arrival order never decides
        the winning revision. Equal event and fetch times must not be ambiguous.
        Validate the entire stream before reserving the single SQLite writer.
        """
        _received(fetched_ms)
        _require(type(sha256) is str and _DIGEST.fullmatch(sha256), "Invalid SHA-256.")
        records = _prepare(series, rows, fetched_ms)
        key = series.key
        with _transaction(self._path, self._identity, write=True) as db:
            _schema(db)
            prior = db.execute(
                "SELECT fetched, samples FROM batch WHERE stream=? AND digest=?",
                (key, sha256),
            ).fetchone()
            if prior is not None:
                stored = db.execute(
                    "SELECT event, payload, fetched FROM observation "
                    "WHERE stream=? AND digest=? ORDER BY event LIMIT ?",
                    (key, sha256, MAX_ROWS + 1),
                )
                # The retry may be later than the original receipt. Check the
                # original time too. One cadence covers the entire batch.
                _received(prior[0])
                _check_event(series.kind, max(records), prior[0])
                _require(
                    prior[1] == len(records)
                    and stored.fetchall()
                    == [(t, records[t], prior[0]) for t in sorted(records)],
                    "Replayed file differs from archived rows.",
                )
                return Receipt(sha256, prior[0], prior[1], True)
            db.execute(
                "INSERT INTO batch VALUES(?,?,?,?)",
                (key, sha256, fetched_ms, len(records)),
            )
            db.executemany(
                "INSERT INTO observation VALUES(?,?,?,?,?)",
                (
                    (key, event, fetched_ms, sha256, payload)
                    for event, payload in records.items()
                ),
            )
        return Receipt(sha256, fetched_ms, len(records), False)

    def read(
        self, series: Series, start_ms: int, stop_ms: int, *, as_of_ms: int
    ) -> tuple[Observation, ...]:
        """Latest known version per event in [start, stop), in event order.

        Both event and receipt must be at or before the cutoff. A damaged
        source receipt fails the request instead of silently hiding its row.
        """
        _clock(start_ms)
        _clock(stop_ms)
        _clock(as_of_ms)
        _require(start_ms < stop_ms, "Empty or reversed window.")
        with _transaction(self._path, self._identity, write=False) as db:
            _schema(db)
            cursor = db.execute(
                """WITH latest AS (
                    SELECT event, max(fetched) AS fetched FROM observation
                    WHERE stream=? AND event>=? AND event<? AND event<=? AND fetched<=?
                    GROUP BY event ORDER BY event LIMIT ?
                )
                SELECT o.event, o.payload, o.fetched, o.digest, b.fetched, b.samples
                FROM latest AS l JOIN observation AS o
                ON o.stream=? AND o.event=l.event AND o.fetched=l.fetched
                LEFT JOIN batch AS b ON b.stream=o.stream AND b.digest=o.digest
                ORDER BY o.event""",
                (
                    series.key,
                    start_ms,
                    stop_ms,
                    as_of_ms,
                    as_of_ms,
                    MAX_ROWS + 1,
                    series.key,
                ),
            )
            return _observations(series, cursor)

    def history(
        self, series: Series, event_ms: int, *, as_of_ms: int
    ) -> tuple[Observation, ...]:
        """Every distinct source receipt for one event, including corrections."""
        _clock(event_ms)
        _clock(as_of_ms)
        with _transaction(self._path, self._identity, write=False) as db:
            _schema(db)
            cursor = db.execute(
                """SELECT o.event,o.payload,o.fetched,o.digest,b.fetched,b.samples
                FROM observation AS o LEFT JOIN batch AS b
                ON b.stream=o.stream AND b.digest=o.digest
                WHERE o.stream=? AND o.event=? AND o.event<=? AND o.fetched<=?
                ORDER BY o.fetched LIMIT ?""",
                (series.key, event_ms, as_of_ms, as_of_ms, MAX_ROWS + 1),
            )
            return _observations(series, cursor)

    def missing(
        self, series: Series, start_ms: int, stop_ms: int, *, as_of_ms: int
    ) -> tuple[int, ...]:
        """Expected, fully closed UTC candle starts absent from an aligned window."""
        _clock(start_ms)
        _clock(stop_ms)
        _clock(as_of_ms)
        period = _CANDLES.get(series.kind)
        if period is None:
            raise ArchiveError("No fixed cadence for this feed.")
        _require(
            start_ms % period == stop_ms % period == 0
            and stop_ms <= as_of_ms
            and 0 < stop_ms - start_ms <= period * MAX_ROWS,
            "Expected a bounded window of closed candles.",
        )
        rows = self.read(series, start_ms, stop_ms, as_of_ms=as_of_ms)
        present = {row.event_ms for row in rows}
        return tuple(t for t in range(start_ms, stop_ms, period) if t not in present)


def _observations(series: Series, cursor: sqlite3.Cursor) -> tuple[Observation, ...]:
    out: list[Observation] = []
    for event, payload, fetched, digest, received, samples in cursor:
        _require(len(out) < MAX_ROWS, "Narrow the requested window.")
        _received(fetched)
        _require(
            received == fetched and 1 <= samples <= MAX_ROWS,
            "Missing or inconsistent source receipt.",
        )
        _require(
            _DIGEST.fullmatch(digest) and len(payload) <= 320, "Invalid stored row."
        )
        fields = tuple(payload.split(" "))
        _require(
            _payload(series.kind, event, fetched, fields) == payload,
            "Noncanonical observation.",
        )
        out.append(Observation(event, fields, fetched, digest))
    return tuple(out)
