"""Private crypto candles in one SQLite file, with the source of every row.

This module never opens a network connection. It reads archive files already on
disk and refuses any that differ from their recorded checksum. Prices are kept as
the exact text received. A missing candle stays missing.

After outages the provider published some hourly candles with impossible times. Those
are left out and listed in the table ``refused``. A daily one stops the build.

The provider allows private copies and forbids hosting them, so a built file must
never be committed. Test periods can be closed. The reader then refuses the dates
unless the caller names the period it is opening.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import sqlite3
import tempfile
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import astuple, dataclass
from decimal import Context, Decimal, localcontext
from pathlib import Path
from types import TracebackType

APPLICATION = 0x43525950
VERSION = 1
DAY = 86400
INTERVALS = (3600, DAY)
MAX_FILE = 16 << 20
_SYMBOL = re.compile(r"[A-Z0-9]{5,20}")
_TIME = re.compile(r"[0-9]{13}|[0-9]{16}")
_NUMBER = re.compile(r"[0-9]{1,24}(?:\.[0-9]{1,18})?")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_SCHEMA = """
CREATE TABLE source(
  id INTEGER PRIMARY KEY, url TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL,
  retrieved INTEGER NOT NULL, candles INTEGER NOT NULL
) STRICT;
CREATE TABLE candle(
  symbol TEXT NOT NULL, seconds INTEGER NOT NULL, start INTEGER NOT NULL,
  open TEXT NOT NULL, high TEXT NOT NULL, low TEXT NOT NULL, close TEXT NOT NULL,
  volume TEXT NOT NULL, quote_volume TEXT NOT NULL, trades INTEGER NOT NULL,
  source INTEGER NOT NULL REFERENCES source(id),
  PRIMARY KEY(symbol, seconds, start)
) STRICT, WITHOUT ROWID;
CREATE TABLE refused(
  source INTEGER NOT NULL REFERENCES source(id), received TEXT NOT NULL,
  reason TEXT NOT NULL, PRIMARY KEY(source, received)
) STRICT, WITHOUT ROWID;
CREATE TABLE closed(
  name TEXT PRIMARY KEY, start INTEGER NOT NULL, stop INTEGER NOT NULL,
  except_symbol TEXT NOT NULL, reason TEXT NOT NULL
) STRICT, WITHOUT ROWID;
"""


class HistoryError(ValueError):
    """A file, row or request that must not be used."""


def _need(ok: object, why: str) -> None:
    if not ok:
        raise HistoryError(why)


@dataclass(frozen=True, slots=True)
class Archive:
    """One downloaded file and the full UTC seconds range it may describe."""

    path: Path
    url: str
    sha256: str
    retrieved: int
    symbol: str
    seconds: int
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class Closed:
    """Dates no ordinary reader may see, for every symbol except one (or none)."""

    name: str
    start: int
    stop: int
    except_symbol: str
    reason: str


@dataclass(frozen=True, slots=True)
class Candle:
    start: int
    open: str
    high: str
    low: str
    close: str
    volume: str
    quote_volume: str
    trades: int


@dataclass(frozen=True, slots=True)
class Receipt:
    """Keep this apart from the file. It is what later runs check against."""

    sha256: str
    content: str
    sources: int
    candles: int
    refused: int


def _days(start: int, stop: int) -> bool:
    return start < stop and start % DAY == 0 and stop % DAY == 0


def _fault(row: list[str], item: Archive) -> str | None:
    """Name what is wrong with a candle's times. It may end early, but never late."""
    unit = 10 ** (len(row[0]) - 10)
    start, end = int(row[0]), int(row[6])
    if start % (item.seconds * unit):
        return "starts off the grid"
    if not 0 <= end - start < item.seconds * unit:
        return "ends outside its period"
    return None


def _candle(row: list[str]) -> Candle:
    _need(all(_NUMBER.fullmatch(x) for x in (*row[1:6], row[7])), "number")
    _need(re.fullmatch(r"[0-9]{1,12}", row[8]), "trade count")
    first, high, low, last = (Decimal(x) for x in row[1:5])
    _need(0 < low <= min(first, last) <= max(first, last) <= high, "price order")
    start = int(row[0][:10])
    opened, top, bottom, final, volume = row[1:6]
    return Candle(start, opened, top, bottom, final, volume, row[7], int(row[8]))


def _rows(item: Archive) -> list[list[str]]:
    blob = item.path.read_bytes()
    _need(hashlib.sha256(blob).hexdigest() == item.sha256, "checksum")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            (member,) = archive.infolist()
            _need(member.file_size <= MAX_FILE, "file size")
            text = archive.read(member).decode("ascii")
    except (zipfile.BadZipFile, UnicodeDecodeError, ValueError) as exc:
        raise HistoryError("unreadable archive") from exc
    rows = list(csv.reader(io.StringIO(text)))
    return rows[1:] if rows and rows[0][:1] == ["open_time"] else rows


def parse(item: Archive) -> tuple[list[Candle], list[tuple[str, str]]]:
    """Return one archive's candles, and the time and fault of each one left out.

    Only an hourly candle with impossible times is left out. Anything else that is
    wrong refuses the whole file.
    """
    _need(_SYMBOL.fullmatch(item.symbol), "symbol")
    _need(item.seconds in INTERVALS and _days(item.start, item.stop), "interval")
    _need(_DIGEST.fullmatch(item.sha256) and item.retrieved >= item.stop, "provenance")
    _need(item.path.stat().st_size <= MAX_FILE, "file size")
    candles, refused, before = [], [], -1
    for row in _rows(item):
        _need(len(row) == 12, "row width")
        _need(_TIME.fullmatch(row[0]) and _TIME.fullmatch(row[6]), "timestamp")
        _need(len(row[0]) == len(row[6]), "timestamp")
        start = int(row[0][:10])
        _need(item.start <= start < item.stop, "row outside the file's dates")
        _need(start > before, "rows out of order")
        before = start
        candle, fault = _candle(row), _fault(row, item)
        _need(fault is None or item.seconds != DAY, f"daily candle {fault}")
        if fault is None:
            candles.append(candle)
        else:
            refused.append((row[0], fault))
    _need(candles, "empty archive")
    return candles, refused


def _content(db: sqlite3.Connection) -> str:
    """Hash every stored fact in key order, so build order cannot change it."""
    digest = hashlib.sha256()
    for query in (
        "SELECT * FROM source ORDER BY id",
        "SELECT * FROM candle ORDER BY symbol, seconds, start",
        "SELECT * FROM refused ORDER BY source, received",
        "SELECT * FROM closed ORDER BY name",
    ):
        for row in db.execute(query):
            digest.update(repr(row).encode("ascii") + b"\n")
    return digest.hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(target: Path, files: Iterable[Archive], closed: Iterable[Closed]) -> Receipt:
    """Write a new owner-only database. Any bad or conflicting row leaves no file."""
    _need(not target.exists(), "target exists")
    items = sorted(files, key=lambda item: item.url)
    _need(items, "no files")
    total = refused = 0
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        draft = Path(work) / "draft.sqlite"
        with closing(sqlite3.connect(draft)) as db:
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA application_id={APPLICATION}")
            db.execute(f"PRAGMA user_version={VERSION}")
            try:
                with db:
                    for number, item in enumerate(items, 1):
                        try:
                            candles, odd = parse(item)
                        except HistoryError as exc:
                            raise HistoryError(f"{item.path.name}: {exc}") from exc
                        total += len(candles)
                        refused += len(odd)
                        db.execute(
                            "INSERT INTO source VALUES(?,?,?,?,?)",
                            (
                                number,
                                item.url,
                                item.sha256,
                                item.retrieved,
                                len(candles),
                            ),
                        )
                        db.executemany(
                            "INSERT INTO candle VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                (item.symbol, item.seconds, *astuple(c), number)
                                for c in candles
                            ),
                        )
                        db.executemany(
                            "INSERT INTO refused VALUES(?,?,?)",
                            ((number, *each) for each in odd),
                        )
                    for period in closed:
                        _need(_days(period.start, period.stop), "closed period")
                        db.execute(
                            "INSERT INTO closed VALUES(?,?,?,?,?)", astuple(period)
                        )
            except sqlite3.IntegrityError as exc:
                raise HistoryError("repeated file, candle or period") from exc
            db.execute("VACUUM")
            content = _content(db)
        with draft.open("rb") as file:
            os.fsync(file.fileno())
        draft.chmod(0o400)
        receipt = Receipt(_digest(draft), content, len(items), total, refused)
        os.link(draft, target)
    return receipt


class CryptoHistory:
    """Read-only access that cannot return a closed date by accident."""

    def __init__(self, path: Path, sha256: str) -> None:
        _need(path.is_file() and _digest(path) == sha256, "database checksum")
        self._db = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True
        )
        marks = [
            self._db.execute(f"PRAGMA {name}").fetchone()[0]
            for name in ("application_id", "user_version")
        ]
        if marks != [APPLICATION, VERSION]:
            self._db.close()
            raise HistoryError("not a crypto history database")

    def __enter__(self) -> CryptoHistory:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._db.close()

    def _admit(
        self,
        symbol: str | None,
        seconds: int,
        start: int,
        stop: int,
        opened: str | None,
    ) -> None:
        # A candle is stored under its start. Whole candles only, or a request that
        # ends inside a closed day would return all of that day.
        _need(all(type(x) is int for x in (seconds, start, stop)), "date range")
        _need(seconds in INTERVALS, "interval")
        _need(start < stop and not (start % seconds or stop % seconds), "date range")
        periods = self._db.execute(
            "SELECT name, except_symbol FROM closed WHERE start < ? AND stop > ?",
            (stop, start),
        )
        for name, spared in periods:
            _need(name == opened or symbol == spared, f"closed period: {name}")

    def candles(
        self,
        symbol: str,
        seconds: int,
        start: int,
        stop: int,
        *,
        opened: str | None = None,
    ) -> Iterator[Candle]:
        """Yield stored candles that start in [start, stop), oldest first."""
        _need(_SYMBOL.fullmatch(symbol), "symbol")
        self._admit(symbol, seconds, start, stop, opened)
        rows = self._db.execute(
            "SELECT start, open, high, low, close, volume, quote_volume, trades"
            " FROM candle WHERE symbol=? AND seconds=? AND start>=? AND start<?"
            " ORDER BY start",
            (symbol, seconds, start, stop),
        )
        return (Candle(*row) for row in rows)

    def turnover(
        self, start: int, stop: int, *, opened: str | None = None
    ) -> dict[str, Decimal]:
        """Return traded value by symbol from daily candles in [start, stop)."""
        self._admit(None, DAY, start, stop, opened)
        totals: dict[str, Decimal] = {}
        rows = self._db.execute(
            "SELECT symbol, quote_volume FROM candle"
            " WHERE seconds=86400 AND start>=? AND start<?",
            (start, stop),
        )
        with localcontext(Context(prec=60)):  # Exact, whatever the caller set.
            for symbol, value in rows:
                totals[symbol] = totals.get(symbol, Decimal(0)) + Decimal(value)
        return totals
