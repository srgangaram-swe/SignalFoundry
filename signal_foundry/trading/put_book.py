"""A simulated $1,000 account that sells weekly Bitcoin puts. No orders, no account.

Each step reads public quotes and adds records to a private file. A record is never
changed, and each one carries a digest of everything before it. The account is always
worked out again from the records, and a record that could not have happened is refused.
So a stopped or repeated step cannot earn a premium twice, hide a loss or replace a
contract that is still open.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final

from signal_foundry.boundary import FoundryError, decode, encode, private_directory
from signal_foundry.trading.crypto_feed import BITCOIN, Feed, NotReady
from signal_foundry.trading.put_market import (
    FRESH,
    LOT,
    Deribit,
    Market,
    Unusable,
    fresh,
    listed,
)
from signal_foundry.trading.put_rule import (
    FRIDAY,
    TREND_DAYS,
    Sale,
    choose,
    expiry_after,
    rising,
    sell,
    strike_for,
    years,
)

START: Final = 1000.0
WEEK: Final = timedelta(days=7)
# A sale may wait this long after Friday's close. Then the week is cash. A nightly job
# gets two chances.
WINDOW: Final = timedelta(hours=30)
MAX_RECORDS: Final = 20_000
# A longer gap between records, or between two answers, is more likely a wrong clock.
MAX_GAP: Final = timedelta(days=366)
MAX_WAIT: Final = timedelta(hours=1)
HOME: Final = Path.home() / ".signal-foundry" / "put-book"
ACTIONS: Final = ("step", "status", "example")
NOT_RISING: Final = "not rising"
TOO_LATE: Final = "no sale in time"
_OURS: Final = 0x50555431  # Marks the file as this program's.
_SCHEMA: Final = (
    "CREATE TABLE record(number INTEGER PRIMARY KEY, made TEXT NOT NULL,"
    " kind TEXT NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL) STRICT"
)
_FIELDS: Final = {
    "open": {"cash"},
    "cash": {"friday", "why"},
    "sell": {"friday", "name", "spot", "premium", "quantity", "mark", "quoted"},
    "value": {"mark", "quoted"},
    "settle": {"name", "settled"},
}
Closes = Callable[[date, int], list[float]]
Clock = Callable[[], datetime]


class Damaged(FoundryError):
    """The records contradict each other. Nothing is added to them."""

    def __init__(self, why: str) -> None:
        super().__init__("put_book_damaged", f"The simulated account: {why}.", 500)


def _wrong_clock(why: str) -> FoundryError:
    return FoundryError("put_book_clock", why)


@dataclass(frozen=True, slots=True)
class Account:
    """What the records add up to."""

    opened: datetime
    made: datetime  # The last record's time.
    valued: datetime  # When ``equity`` was true.
    cash: float = START
    equity: float = START
    high: float = START
    sale: Sale | None = None
    quoted: datetime | None = None  # When the open contract's last mark was made.
    decided: date | None = None  # The last Friday that was decided.
    sales: int = 0
    paid_out: int = 0
    records: int = 1
    digest: str = ""

    @property
    def due(self) -> date:
        """The next Friday to decide. Weeks over before the opening do not count."""
        if self.decided is not None:
            return self.decided + WEEK
        friday = friday_before(self.opened)
        return friday if self.opened <= deadline(friday) else friday + WEEK


def friday_before(now: datetime) -> date:
    """The last Friday whose day is over."""
    day = now.date() - timedelta(days=1)
    return day - timedelta(days=(day.weekday() - FRIDAY) % 7)


def decision(friday: date) -> datetime:
    """The first moment at which a Friday's close is known."""
    return datetime.combine(friday + timedelta(days=1), time(), UTC)


def deadline(friday: date) -> datetime:
    return decision(friday) + WINDOW


def _real(body: dict[str, Any], key: str) -> float:
    value = body[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a number")
    return float(value)


def _utc(text: object) -> datetime:
    if not isinstance(text, str):
        raise ValueError("Expected a time")
    found = datetime.fromisoformat(text)
    if found.utcoffset() != timedelta(0):
        raise ValueError("Expected a time in UTC")
    return found


def _begin(made: datetime, kind: str, body: dict[str, Any]) -> Account:
    if kind != "open" or body != {"cash": START}:
        raise Damaged("it does not begin with its opening")
    return Account(opened=made, made=made, valued=made)


def _marked(now: Account, body: dict[str, Any], sale: Sale) -> Account:
    """Value an open contract and check that the quote belongs to this moment."""
    made, mark, quoted = now.made, _real(body, "mark"), _utc(body["quoted"])
    if not 0 <= mark <= sale.put.strike:
        raise Damaged("a put is worth from zero to its strike")
    if not timedelta(0) <= made - quoted <= FRESH or made >= sale.put.expiry:
        raise Damaged("a quote is from another moment")
    if now.quoted is not None and quoted < max(now.quoted, sale.sold):
        raise Damaged("a quote is older than one already used")
    return _worth(replace(now, quoted=quoted), now.cash - sale.quantity * mark)


def _worth(now: Account, equity: float) -> Account:
    high = max(now.high, equity)
    return replace(now, equity=equity, high=high, valued=now.made)


def _apply(old: Account, made: datetime, kind: str, body: dict[str, Any]) -> Account:
    """Add one record to the account, or refuse one that cannot follow."""
    if not timedelta(0) <= made - old.made <= MAX_GAP:
        raise Damaged("a record is out of order, or years after the one before it")
    if kind not in _FIELDS or kind == "open" or set(body) != _FIELDS[kind]:
        raise Damaged("a record has an unknown kind or shape")
    now = replace(old, made=made)
    if kind == "value":
        if old.sale is None:
            raise Damaged("a value has no contract")
        return _marked(now, body, old.sale)
    if kind == "settle":
        sale = old.sale
        if sale is None or sale.put.name != body["name"]:
            raise Damaged("a contract settled that was not open")
        if made < sale.put.expiry:
            raise Damaged("a contract settled too early")
        settled = _real(body, "settled")
        cash = old.cash - sale.cost(settled)
        under = old.paid_out + (settled < sale.put.strike)
        now = replace(now, cash=cash, sale=None, quoted=None, paid_out=under)
        return _worth(now, cash)
    if old.sale is not None:
        raise Damaged("a contract was replaced before it settled")
    friday = date.fromisoformat(body["friday"])
    if friday != old.due:
        raise Damaged("a week was decided twice or left out")
    late = kind == "cash" and body["why"] == TOO_LATE
    if made < decision(friday) or (made > deadline(friday)) != late:
        raise Damaged("a week was decided at the wrong time")
    now = replace(now, decided=friday)
    if kind == "cash":
        if body["why"] not in (NOT_RISING, TOO_LATE):
            raise Damaged("a cash week has no reason")
        return _worth(now, old.cash)
    put, spot = listed(body["name"]), _real(body, "spot")
    if put.expiry != expiry_after(friday) or put.strike >= spot:
        raise Damaged("a contract does not fit the rule")
    found = sell(put, made, spot, _real(body, "premium"), old.cash, LOT)
    if found is None or found.quantity != _real(body, "quantity"):
        raise Damaged("a sale is not the size that cash covers")
    cash = old.cash + found.income
    now = replace(now, cash=cash, sale=found, sales=old.sales + 1)
    return _marked(now, body, found)


def _digest(before: str, number: int, made: str, kind: str, body: str) -> str:
    return hashlib.sha256(encode([before, number, made, kind, body])).hexdigest()


class Book:
    """The record file. One writer at a time, and only ever at the end.

    It finds accidents, not forgery. Whoever can write the file can also put an older
    or a wholly new one in its place.
    """

    def __init__(self, folder: Path, *, create: bool = False) -> None:
        """Open an account, or begin one in a folder that is new or empty."""
        self._path = private_directory(folder, create=create) / "book.sqlite"
        new = create and not os.path.lexists(self._path)
        if new:
            if any(folder.iterdir()):
                raise FoundryError("put_book_folder", "Choose an empty folder.")
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            os.close(os.open(self._path, flags, 0o600))
        elif not os.path.lexists(self._path):
            raise FoundryError("put_book", "There is no simulated account yet.", 404)
        self._check()
        if new:
            with self._connect("rw") as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(_SCHEMA)
                db.execute(f"PRAGMA application_id = {_OURS}")
                db.execute("COMMIT")

    def _check(self) -> None:
        for path, kind in (
            (self._path.parent, stat.S_ISDIR),
            (self._path, stat.S_ISREG),
        ):
            found = path.lstat()
            if not kind(found.st_mode) or found.st_uid != os.getuid():
                raise Damaged("its file or folder is not this user's own")
            if found.st_mode & 0o077:
                raise Damaged("other users can open its file or folder")
        if found.st_nlink != 1:
            raise Damaged("its file has a second name")

    @contextmanager
    def _connect(self, mode: str) -> Iterator[sqlite3.Connection]:
        self._check()
        uri = f"{self._path.absolute().as_uri()}?mode={mode}"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
                db.isolation_level = None
                yield db
        except sqlite3.Error as exc:
            raise Damaged("its file cannot be read or written") from exc

    @contextmanager
    def alone(self) -> Iterator[None]:
        """Keep a second step out. Its price files and decisions would collide."""
        self._snapshot()  # Refuse a file that is not ours before adding one beside it.
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        handle = os.open(self._path.with_name("step.lock"), flags, 0o600)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        except BlockingIOError as exc:
            raise FoundryError(
                "put_book_busy", "Another step is running.", 409
            ) from exc
        finally:
            os.close(handle)

    def _snapshot(self) -> Account | None:
        """Read everything from one moment, even while another step adds a record."""
        with self._connect("ro") as db:
            db.execute("BEGIN")
            return self._load(db)

    def _load(self, db: sqlite3.Connection) -> Account | None:
        account, digest = None, ""
        ((ours,),) = db.execute("PRAGMA application_id")
        ((count,),) = db.execute("PRAGMA user_version")
        if ours != _OURS:
            raise Damaged("its file belongs to something else")
        query = "SELECT number, made, kind, body, digest FROM record ORDER BY number"
        number = 0
        for found, made, kind, body, mine in db.execute(query):
            number += 1
            if found != number or number > MAX_RECORDS:
                raise Damaged("a record is missing, or there are too many")
            if mine != _digest(digest, number, made, kind, body):
                raise Damaged("a record was changed")
            digest = mine
            try:
                when, what = _utc(made), decode(body.encode())
                if not isinstance(what, dict):
                    raise ValueError("Expected a table")
                if account is None:
                    account = _begin(when, kind, what)
                else:
                    account = _apply(account, when, kind, what)
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                FoundryError,
            ) as exc:
                if isinstance(exc, Damaged):
                    raise
                raise Damaged("a record cannot be read") from exc
            account = replace(account, records=number, digest=digest)
        if number != count:
            raise Damaged("its last records are missing")
        return account

    def account(self) -> Account:
        account = self._snapshot()
        if account is None:
            raise FoundryError("put_book", "There is no simulated account yet.", 404)
        return account

    def add(
        self, after: Account | None, made: datetime, kind: str, body: object
    ) -> Account:
        """Append one record if nothing was added since ``after`` was read."""
        with self._connect("rw") as db:
            db.execute("BEGIN IMMEDIATE")
            if self._load(db) != after:
                raise FoundryError(
                    "put_book_busy", "Another step changed the simulated account.", 409
                )
            number = after.records + 1 if after else 1
            row = (number, made.isoformat(), kind, encode(body).decode())
            digest = _digest(after.digest if after else "", *row)
            db.execute("INSERT INTO record VALUES(?,?,?,?,?)", (*row, digest))
            db.execute(f"PRAGMA user_version = {number}")
            account = self._load(db)  # Refuses a record that cannot follow.
            db.execute("COMMIT")
        assert account is not None
        return account

    def start(self, now: datetime) -> Account:
        """Return the account, opened now if it is new."""
        account = self._snapshot()
        if account is None:
            return self.add(None, now, "open", {"cash": START})
        if now <= account.made:
            raise _wrong_clock("The clock is behind the last record.")
        if now - account.made > MAX_GAP:
            raise _wrong_clock("The last record is over a year old. Use a new folder.")
        return account


class _Step:
    """One run. Every time it records is read after the answers it depends on."""

    def __init__(
        self, book: Book, market: Market, closes: Closes, clock: Clock
    ) -> None:
        self._book, self._market, self._closes = book, market, closes
        self._clock = clock
        self._last = self._read()
        self.account = book.start(self._last)
        self.said: list[str] = []

    def _read(self) -> datetime:
        now = self._clock()
        if now.utcoffset() != timedelta(0):
            raise ValueError("The clock must be in UTC")
        return now

    def _now(self) -> datetime:
        now, before = self._read(), self._last
        if not timedelta(0) <= now - before <= MAX_WAIT:
            raise _wrong_clock("The clock went back or jumped during this step.")
        self._last = now
        return now

    def _add(self, made: datetime, kind: str, **body: object) -> None:
        self.account = self._book.add(self.account, made, kind, body)

    def run(self) -> None:
        sale = self.account.sale
        if sale is None or self._now() >= sale.put.expiry:
            if sale is not None and not self._settle(sale):
                return
            self._decide()
        else:
            self._value(sale)

    def _settle(self, sale: Sale) -> bool:
        settled = self._market.delivery(sale.put.expiry.date())
        if settled is None:
            # Never guess it. The contract stays open, so nothing new can be sold.
            self.said.append("waiting for the official delivery price")
            return False
        self._add(self._now(), "settle", name=sale.put.name, settled=settled)
        self.said.append("a contract settled")
        return True

    def _value(self, sale: Sale) -> None:
        quote = self._market.quote(sale.put.name)
        now = self._now()
        seen = max(self.account.quoted or sale.sold, sale.sold)
        if quote.name != sale.put.name or not fresh(quote, now) or quote.at < seen:
            self.said.append("the quote is not fresh, so no value today")
        elif now < sale.put.expiry:
            quoted = quote.at.isoformat()
            self._add(now, "value", mark=quote.mark, quoted=quoted)

    def _decide(self) -> None:
        now, missed = self._now(), 0
        while now > deadline(self.account.due):
            self._add(now, "cash", friday=str(self.account.due), why=TOO_LATE)
            now, missed = self._now(), missed + 1
        if missed:
            self.said.append("no sale in time, so a missed week is cash")
        friday = self.account.due
        if now < decision(friday):
            return
        try:
            up = rising(self._closes(friday, TREND_DAYS + 1))
        except NotReady:
            self.said.append("waiting for Friday's price")
            return
        if up:
            self.said.append(self._sell(friday))
        elif (now := self._now()) <= deadline(friday):
            self._add(now, "cash", friday=str(friday), why=NOT_RISING)
            self.said.append("Bitcoin is not rising, so cash this week")

    def _sell(self, friday: date) -> str:
        """Choose the contract first. Only then read its price."""
        market, expiry = self._market, expiry_after(friday)
        level, spot = market.volatility(friday), market.spot()
        puts = market.puts(expiry)
        cutoff = self._now()
        goal = strike_for(spot, years(cutoff, expiry), level)
        # A contract listed later than this choice was not there to be chosen.
        known = [put for put in puts if put.created and put.created <= cutoff]
        put = choose(known, expiry, goal, spot)
        if put is None:
            return "no fitting contract is listed, so no sale yet"
        quote = market.quote(put.name)
        now = self._now()
        if now > deadline(friday):
            return "the answers came too late, so no sale"
        listed_at = put.created or cutoff
        if quote.name != put.name or not fresh(quote, now) or quote.at < listed_at:
            return "the quote is not fresh, so no sale yet"
        if quote.bid is None or put.strike >= quote.spot:
            return "nobody bids, or the price fell to the strike, so no sale yet"
        sale = sell(put, now, quote.spot, quote.bid, self.account.cash, LOT)
        if sale is None:
            return "the account cannot back one contract"
        if quote.size < sale.quantity:
            return "the bid is too small, so no sale yet"
        self._add(
            now,
            "sell",
            friday=str(friday),
            name=put.name,
            spot=quote.spot,
            premium=quote.bid,
            quantity=sale.quantity,
            mark=quote.mark,
            quoted=quote.at.isoformat(),
        )
        return "sold one week's put"


def step(book: Book, market: Market, closes: Closes, clock: Clock) -> list[str]:
    """Settle, sell or value what is due now. Repeating it at any time is safe."""
    run = _Step(book, market, closes, clock)
    run.run()
    return run.said


def status(account: Account) -> dict[str, object]:
    """The simulated account in plain numbers. Private, like the quotes behind it."""
    sale = account.sale
    return {
        "simulated": True,
        "started_with": START,
        "value": round(account.equity, 2),
        "valued_at": account.valued.isoformat(),
        "under_highest_value": round(account.equity / account.high - 1, 4),
        "open_contract": sale.put.name if sale else None,
        "sales": account.sales,
        "settled_with_a_payment": account.paid_out,
        "last_record": account.made.isoformat(),
        "next_friday_to_decide": str(account.due),
    }


def add_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = commands.add_parser(
        "put-book", help="Simulated weekly puts. No orders, no account"
    )
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--folder", type=Path, default=HOME, help="Its private folder")


def main(args: argparse.Namespace) -> object:
    if args.action == "example":
        from signal_foundry.trading.put_example import example

        return example()
    if args.action == "status":
        return status(Book(args.folder).account())
    book = Book(args.folder, create=True)

    def closes(last: date, count: int) -> list[float]:
        return Feed(args.folder / "prices").closes(BITCOIN, last, count)

    try:
        with book.alone():
            said = step(book, Deribit(), closes, lambda: datetime.now(UTC))
    except Unusable as exc:
        raise FoundryError("put_book_quotes", f"{exc}.", 503) from exc
    return status(book.account()) | {"today": said}
