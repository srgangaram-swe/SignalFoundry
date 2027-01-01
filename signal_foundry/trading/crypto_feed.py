"""Weekly prices for the crypto rule, from Binance's public daily files.

Each file is checked against its published checksum, kept privately and parsed by the
same code that built the research database. The provider forbids hosting its prices, so
the folder must never be committed or served.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import re
import ssl
import time
import zipfile
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

from signal_foundry.boundary import private_directory, read_file
from signal_foundry.trading.crypto_history import DAY, Archive, HistoryError, parse
from signal_foundry.trading.crypto_trend import CLOSES, bitcoin_share, targets

HOST: Final = "data.binance.vision"
BITCOIN: Final = "BTCUSDT"
MAX_BYTES: Final = 1 << 20
Get = Callable[[str], bytes | None]


class NotReady(Exception):
    """A file is not published or not fetched yet. Try again later."""


def download(paths: Iterable[str]) -> Iterable[bytes | None]:
    """Yield each public file, or None for a 404. One host, no redirect, no key."""
    context = ssl.create_default_context()
    with closing(http.client.HTTPSConnection(HOST, timeout=10, context=context)) as web:
        for path in paths:
            try:
                web.request("GET", path, headers={"User-Agent": "signal-foundry"})
                reply = web.getresponse()
                body = reply.read(MAX_BYTES + 1)
            except (OSError, http.client.HTTPException) as exc:
                raise NotReady("The price host did not answer") from exc
            if reply.status == 404:
                yield None
                continue
            if reply.status != 200 or len(body) > MAX_BYTES:
                raise NotReady("The price host refused or sent too much")
            yield body


def _get(path: str) -> bytes | None:
    return next(iter(download((path,))))


def _holds(body: bytes, stem: str) -> bool:
    """Check that an archive holds only the table it is named after."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            return archive.namelist() == [f"{stem}.csv"]
    except zipfile.BadZipFile:
        return False


def _path(pair: str, day: date) -> str:
    return f"/data/spot/daily/klines/{pair}/1d/{pair}-1d-{day}.zip"


def _write(target: Path, content: bytes) -> Path:
    """Write a draft beside its target, safely on disk. The caller renames it."""
    draft = target.with_name(target.name + ".part")
    with draft.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    return draft


def _price(path: Path, pair: str, day: date, digest: str) -> float | None:
    """Return a day's closing price, or None for a day without trades."""
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    try:
        candles, _ = parse(
            Archive(
                path=path,
                url=f"https://{HOST}{_path(pair, day)}",
                sha256=digest,
                # Required, but not saved. The file's own date says when it came.
                retrieved=start + DAY,
                symbol=pair,
                seconds=DAY,
                start=start,
                stop=start + DAY,
            )
        )
    except HistoryError as exc:
        raise NotReady("A price file cannot be read") from exc
    # A day without trades has no price, as in the test of the rule.
    (candle,) = candles
    return float(candle.close) if float(candle.volume) > 0 else None


class Feed:
    """Decide the week's shares once every file for the last 91 days is on disk."""

    def __init__(self, folder: Path, get: Get = _get, budget: float = 40) -> None:
        self._folder = private_directory(folder, create=True)
        self._get = get
        self._budget = budget

    def _ask(self, path: str, stop: float) -> bytes | None:
        if time.monotonic() >= stop:
            raise NotReady("Still fetching files")
        return self._get(path)

    def _file(self, pair: str, day: date, stop: float) -> tuple[Path, str] | None:
        """Return a checked file and its checksum. None if it was never published."""
        path = _path(pair, day)
        kept = self._folder / path.rsplit("/", 1)[1]
        note = kept.with_suffix(".sha256")
        body = read_file(kept, MAX_BYTES) if kept.exists() else None
        # What is known about this day already. A decision may have used it.
        known = {hashlib.sha256(body).hexdigest()} if body is not None else set()
        if note.exists():
            known.add(read_file(note, 4096).decode("ascii", "replace"))
        if len(known) > 1 or (body is not None and not _holds(body, kept.stem)):
            raise NotReady("A kept price file is damaged or misnamed")
        if body is not None and note.exists():
            return kept, known.pop()
        promised = self._ask(path + ".CHECKSUM", stop)
        if promised is None:
            if known:
                raise NotReady("A day that was published has gone")
            return None
        # The checksum must name this file, or it could vouch for another coin's.
        name = re.escape(kept.name.encode("ascii"))
        found = re.fullmatch(rb"([0-9a-f]{64})  " + name + rb"\s*", promised)
        if not found:
            raise NotReady("A checksum does not name its price file")
        digest = found.group(1).decode("ascii")
        if known - {digest}:
            raise NotReady("A day that was published has changed")
        body = self._ask(path, stop)
        if body is None:
            raise NotReady("A price file is only partly published")
        if hashlib.sha256(body).hexdigest() != digest or not _holds(body, kept.stem):
            raise NotReady("A price file does not match its checksum or name")
        draft = _write(kept, body)
        try:
            # Keep only a file that can be used, so that a corrected one can follow.
            _price(draft, pair, day, digest)
        except NotReady:
            draft.unlink()
            raise
        draft.replace(kept)
        _write(note, digest.encode("ascii")).replace(note)
        return kept, digest

    def _close(self, pair: str, day: date, stop: float) -> tuple[float | None, str]:
        found = self._file(pair, day, stop)
        if found is None:
            return None, "missing"
        path, digest = found
        return _price(path, pair, day, digest), digest

    def warm(self, pairs: tuple[str, ...], monday: date) -> bool:
        """Fetch the files for a coming Monday, except the last day. True when done."""
        stop = time.monotonic() + self._budget
        try:
            for pair in (BITCOIN, *pairs):
                for n in range(CLOSES, 1, -1):
                    found = self._file(pair, monday - timedelta(days=n), stop)
                    if found is None and pair == BITCOIN:
                        return False  # The rule needs every day of Bitcoin.
        except NotReady:
            return False
        return True

    def closes(self, pair: str, last: date, count: int) -> list[float]:
        """Return a pair's daily closes, oldest first. Every day must have one."""
        stop = time.monotonic() + self._budget
        found = []
        for n in range(count):  # The last day first, as it is the one that is late.
            close, _ = self._close(pair, last - timedelta(days=n), stop)
            if close is None:
                raise NotReady("A day's price is not published")
            found.append(close)
        return found[::-1]

    def decide(
        self, pairs: tuple[str, ...], monday: date, *, patient: bool = False
    ) -> tuple[dict[str, float], str]:
        """Return each pair's share, and a record of the price files used.

        Bitcoin alone has a rule of its own, which decides on any day.

        The record is a digest of every checksum, then each file that was missing. A
        missing file for the last day may only be late, so it stops the decision. With
        patience an older one does too. Otherwise it is a gap, as in the test. Bitcoin
        may have none, because it opens or shuts the gate.
        """
        alone = pairs == (BITCOIN,)
        if alone:
            pairs = ()
        elif monday.weekday() or len(set(pairs)) != len(pairs) or BITCOIN in pairs:
            raise ValueError("Decide on a Monday, for distinct coins except Bitcoin")
        days = [monday - timedelta(days=n) for n in range(CLOSES, 0, -1)]
        stop = time.monotonic() + self._budget
        evidence, missing = hashlib.sha256(), []
        series: dict[str, list[float | None]] = {}
        # Last day first, so a wait for publication costs one request.
        for pair in (BITCOIN, *pairs):
            if self._file(pair, days[-1], stop) is None:
                raise NotReady("The last day is not published yet")
        for pair in (BITCOIN, *pairs):
            series[pair] = []
            for day in days:
                close, digest = self._close(pair, day, stop)
                if digest == "missing":
                    if patient or pair == BITCOIN:
                        raise NotReady("An earlier day is missing")
                    missing.append(f"{pair} {day}")
                series[pair].append(close)
                evidence.update(f"{pair} {day} {digest}\n".encode("ascii"))
        bitcoin = series.pop(BITCOIN)
        if None in bitcoin:
            raise NotReady("Bitcoin has a day without trades")
        record = "; ".join((evidence.hexdigest(), *missing))
        if alone:
            return {BITCOIN: bitcoin_share(bitcoin, monday.weekday())}, record
        return targets(bitcoin, series), record
