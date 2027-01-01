"""Run one crypto paper campaign: a ledger, and one careful step at a time.

Each step reads the account afresh, does at most one thing and saves it. An order is
saved before it can be sent, and no second one starts until the first is settled
against the account. A crash at any point is resolved by the next step.

This can only reach Alpaca's paper account. It has no live mode.
"""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError, decode, encode, private_directory
from signal_foundry.trading.control import alerts, host
from signal_foundry.trading.control.state import (
    FROZEN,
    Command,
    Facts,
    Hold,
    Holds,
    Market,
    Orders,
    Party,
    Style,
    command,
    fault,
    limit,
    permissions,
    recover,
)
from signal_foundry.trading.crypto_book import (
    QUOTE_AGE,
    ZERO,
    Book,
    Broker,
    Fill,
    Held,
    Order,
    Side,
    Unavailable,
    Uncertain,
    View,
    equity,
    goals,
    pick,
    settle,
)
from signal_foundry.trading.crypto_feed import NotReady
from signal_foundry.trading.models import Digest, Instant, Record

IDLE: Final = 60  # Seconds between steps, with nothing going on.
BUSY: Final = 10
MARK: Final = 300
ABSENT_AFTER: Final = timedelta(minutes=2)
ABSENT_LOOKS: Final = 3
PATIENCE: Final = 12  # Hours to wait on Monday for a missing quote or old file.
CANCEL_AFTER: Final = timedelta(seconds=30)
GIVE_UP: Final = timedelta(minutes=10)
CLAIM_AGE: Final = timedelta(seconds=15)
SEPARATE: Final = timedelta(minutes=1)
LEAVE_LATE: Final = timedelta(hours=1)
TRIES: Final = 5
LOOKUPS: Final = 5
MISSED: Final = (
    "Signal Foundry PAPER\n\nThis week's crypto decision was missed. It did not get "
    "the prices it needed on Monday. It keeps what it holds and will not buy until "
    "next Monday."
)
CONTRADICTION: Final = "An order's reports contradict each other."
LEAVING: Final = frozenset({"loss", "exit"})
MAX_LOSS_PCT: Final = 15
MISSED_DAY: Final = (
    "Signal Foundry PAPER\n\nYesterday's Bitcoin decision was missed. It did not get "
    "the prices it needed. It keeps what it holds and tries again today."
)
FULL: Final = Decimal("0.95")  # Holding this much of the goal, leave it alone.

Pair = Annotated[str, Field(pattern=r"^[A-Z0-9]{2,12}/USD$")]
Source = Annotated[str, Field(pattern=r"^[A-Z0-9]{2,15}USDT$")]


class Campaign(Record):
    """What the owner approved. Fixed for the life of the ledger."""

    schema_version: Literal["crypto-paper-1"] = "crypto-paper-1"
    environment: Literal["alpaca-paper"] = "alpaca-paper"
    account: Digest
    code: Digest
    approved: str = Field(min_length=1, max_length=400)
    year: int = Field(ge=2026, le=2099, strict=True)
    coins: tuple[Source, ...] = Field(min_length=1, max_length=10)
    start: date
    days: int = Field(ge=1, le=120, strict=True)
    # "bitcoin-daily" holds only Bitcoin or cash, and decides every day.
    rule: Literal["coins-weekly", "bitcoin-daily"] = "coins-weekly"
    capital: int = Field(ge=100, le=1000, strict=True)
    loss_pct: int = Field(ge=1, le=MAX_LOSS_PCT, strict=True)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.daily:
            if self.coins != ("BTCUSDT",) or self.start.year != self.year:
                raise ValueError("The Bitcoin rule trades only Bitcoin")
            return self
        if self.capital > 500:
            raise ValueError("The weekly rule was approved for $500 at most")
        if self.coins != tuple(sorted(set(self.coins))) or "BTCUSDT" in self.coins:
            raise ValueError("List distinct coins in order, without Bitcoin")
        if not self.start.year == self.last.year == self.year:
            raise ValueError("One campaign uses one year's coin list")
        return self

    @property
    def daily(self) -> bool:
        return self.rule == "bitcoin-daily"

    def decision_day(self, today: date) -> date:
        """Return today for the daily rule, and this week's Monday otherwise."""
        return today if self.daily else today - timedelta(days=today.weekday())

    @property
    def last(self) -> date:
        return self.start + timedelta(days=self.days - 1)

    @property
    def pairs(self) -> tuple[str, ...]:
        return tuple(pair_of(coin) for coin in self.coins)


def pair_of(source: str) -> str:
    return source.removesuffix("USDT") + "/USD"


class Amounts(Record):
    quantity: str
    room: str

    @classmethod
    def of(cls, held: Held) -> Self:
        return cls(quantity=f"{held.quantity:f}", room=f"{held.room:f}")

    def held(self) -> Held:
        return Held(Decimal(self.quantity), Decimal(self.room))


class State(Record):
    """Everything that changes. ``version`` stops two writers overwriting each other."""

    version: int = Field(ge=0, strict=True)
    holds: Holds
    start_cash: str
    cash: Amounts
    coins: dict[Pair, Amounts]
    total: str  # The last value that could be worked out.
    high: str
    low: bool = False  # The last separate reading was past the loss limit.
    checked: Instant | None = None  # When that reading was taken.
    quoted: dict[Pair, Instant] = {}  # The quotes it used.
    checked_total: str  # What it said.
    odd_since: Instant | None = None  # The account and the book first disagreed.
    left_since: Instant | None = None  # When an exit or a loss was first saved.
    sold: bool = False  # At the last look, nothing was large enough to sell.
    stepped: Instant | None = None
    valued: Instant | None = None  # When ``total`` was last worked out.
    looks: int = Field(default=0, ge=0, strict=True)  # In a row, order not found.
    looked: str = ""  # The last order asked about again, of those never found.
    alerts: alerts.AlertLog
    told_missed: date | None = None  # The last missed Monday the owner heard about.

    def book(self) -> Book:
        return Book(self.cash.held(), {p: a.held() for p, a in self.coins.items()})


@dataclass(frozen=True, slots=True)
class Ticket:
    order: Order
    at: datetime
    broker_id: str | None = None  # As first reported. It can never change.
    filled: Decimal = ZERO  # The most reported so far. It can never shrink.


@dataclass(frozen=True, slots=True)
class Week:
    monday: date  # Any day, for the daily rule.
    goals: dict[str, Decimal]
    most: dict[str, Decimal]  # Dollars each coin may reach.


_TICKET: Final = "client, pair, side, quantity, limit_price, at, broker_id, filled"


def _ticket(
    row: tuple[str, str, Side, str, str, str, str | None, str | None],
) -> Ticket:
    client, pair, side, quantity, price, at, broker_id, filled = row
    order = Order(client, pair, side, Decimal(quantity), Decimal(price))
    seen = Decimal(filled or 0)
    return Ticket(order, datetime.fromisoformat(at), broker_id, seen)


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    """Facts from one local commit. The account can already have changed."""

    state: State
    week: Week | None
    waiting: bool
    absent: int


class Changed(Exception):
    """Someone else wrote first. Start the step again."""


_SYNC = 2  # Survive a power cut: SQLite FULL, and a real flush on this Mac.
_SCHEMA = """
CREATE TABLE campaign(id INTEGER PRIMARY KEY CHECK(id=1), value BLOB NOT NULL) STRICT;
CREATE TABLE state(id INTEGER PRIMARY KEY CHECK(id=1), value BLOB NOT NULL) STRICT;
CREATE TABLE orders(
  number INTEGER PRIMARY KEY, client TEXT NOT NULL UNIQUE, at TEXT NOT NULL,
  week TEXT NOT NULL, pair TEXT NOT NULL, side TEXT NOT NULL, quantity TEXT NOT NULL,
  limit_price TEXT NOT NULL, leaving INTEGER NOT NULL, expires TEXT NOT NULL,
  result TEXT,
  filled TEXT, price TEXT, broker_id TEXT, settled TEXT
) STRICT;
CREATE UNIQUE INDEX one_open ON orders((result IS NULL)) WHERE result IS NULL;
CREATE TABLE week(
  monday TEXT PRIMARY KEY, at TEXT NOT NULL, total TEXT NOT NULL,
  shares BLOB NOT NULL, goals BLOB NOT NULL, most BLOB NOT NULL,
  evidence TEXT NOT NULL
) STRICT;
CREATE TABLE mark(
  at INTEGER PRIMARY KEY, total TEXT NOT NULL, high TEXT NOT NULL
) STRICT;
CREATE TABLE event(
  number INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL,
  detail TEXT NOT NULL
) STRICT;
"""


class Ledger:
    """One private SQLite file for one campaign."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._read_only = read_only
        if not path.is_file() or path.stat().st_mode & 0o077:
            raise FoundryError("crypto_ledger", "No private campaign ledger here.", 409)
        self._path = path
        with self._open() as db:
            self.campaign = self._campaign(db)

    @staticmethod
    def _campaign(db: sqlite3.Connection) -> Campaign:
        row = db.execute("SELECT value FROM campaign").fetchone()
        if row is None:
            raise FoundryError("crypto_ledger", "The campaign is missing.", 409)
        return Campaign.model_validate(decode(row[0]))

    def _private_file(self) -> os.stat_result:
        """A retained reader cannot rely on permissions checked at construction."""
        folder = private_directory(self._path.parent)
        try:
            parent = folder.lstat()
            info = self._path.lstat()
        except OSError as exc:
            raise FoundryError(
                "crypto_ledger", "Cannot verify the ledger.", 409
            ) from exc
        if (
            not stat.S_ISDIR(parent.st_mode)
            or parent.st_mode & 0o077
            or parent.st_uid != os.getuid()
            or not stat.S_ISREG(info.st_mode)
            or info.st_mode & 0o077
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
        ):
            raise FoundryError("crypto_ledger", "No private campaign ledger here.", 409)
        return info

    @contextmanager
    def _open(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        # Never create a file here. A missing ledger must stop everything.
        initial = self._private_file() if read_only or self._read_only else None
        mode = "ro" if initial else "rw"
        name = f"{self._path.absolute().as_uri()}?mode={mode}"
        with closing(
            sqlite3.connect(name, uri=True, timeout=10, autocommit=True)
        ) as db:
            if initial is None:
                db.execute(f"PRAGMA synchronous={_SYNC}")
                db.execute(f"PRAGMA fullfsync={_SYNC}")
            else:
                db.execute("PRAGMA query_only=ON")
            yield db
            if initial is not None and not os.path.samestat(
                initial, self._private_file()
            ):
                raise FoundryError("crypto_ledger", "The ledger was replaced.", 409)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    @classmethod
    def create(
        cls,
        path: Path,
        campaign: Campaign,
        view: View,
        now: datetime,
        before: Book | None = None,
    ) -> Self:
        """Start from an account with no orders, and no coins it could sell.

        ``before`` is what the last campaign left. Its late fees can still arrive.
        """
        if (
            view.account != campaign.account
            or view.blocked
            or view.working
            or view.foreign
            or view.coins.keys() != set(campaign.pairs)
            or not all(c.tradable for c in view.coins.values())
            or any(c.quantity >= c.minimum for c in view.coins.values())
            or view.cash < campaign.capital
        ):
            raise FoundryError(
                "crypto_start", "Start from the approved, empty paper account.", 409
            )
        capital = str(campaign.capital)
        due = {p: h.room for p, h in before.coins.items()} if before else {}
        state = State(
            version=0,
            holds=Holds(
                schema_version="paper-holds-2",
                revision=0,
                active=(Hold(reason="restart"),),
            ),
            start_cash=f"{view.cash:f}",
            cash=Amounts.of(Held(view.cash, before.cash.room if before else ZERO)),
            # An earlier campaign can leave crumbs below the smallest order.
            coins={
                p: Amounts.of(Held(view.coins[p].quantity, due.get(p, ZERO)))
                for p in campaign.pairs
            },
            total=capital,
            high=capital,
            checked_total=capital,
            alerts=alerts.AlertLog(day=now.astimezone(UTC).date()),
        )
        path.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO campaign VALUES(1,?)", (encode(campaign.wire()),))
            db.execute("INSERT INTO state VALUES(1,?)", (encode(state.wire()),))
        return cls(path)

    def state(self) -> State:
        with self._open() as db:
            return self._state(db)

    @staticmethod
    def _state(db: sqlite3.Connection) -> State:
        row = db.execute("SELECT value FROM state").fetchone()
        if row is None:
            raise FoundryError("crypto_ledger", "The campaign state is missing.", 409)
        return State.model_validate(decode(row[0]))

    def status_snapshot(self) -> StatusSnapshot:
        """Read one committed view or refuse a campaign handover.

        The first SELECT pins the snapshot. Closing the private connection also
        releases it on error. Count missing orders in SQLite so a long history
        costs one scan and constant extra space. No broker or message calls.
        """
        with self._open(read_only=True) as db:
            db.execute("BEGIN")
            if self._campaign(db) != self.campaign:
                raise FoundryError("crypto_ledger", "The ledger was replaced.", 409)
            state = self._state(db)
            week = self._week(db)
            waiting = self._waiting(db) is not None
            absent, unknown = db.execute(
                "SELECT count(*) FILTER (WHERE result='absent'),"
                " count(*) FILTER (WHERE result NOT IN ('absent','done')) FROM orders"
            ).fetchone()
            if unknown:
                raise FoundryError("crypto_ledger", "Unknown order result.", 409)
            db.execute("COMMIT")
        return StatusSnapshot(state, week, waiting, absent)

    def _save(self, db: sqlite3.Connection, state: State, now: datetime) -> State:
        """Write over exactly the version that was read, and log what changed."""
        (value,) = db.execute("SELECT value FROM campaign").fetchone()
        if value != encode(self.campaign.wire()):
            raise FoundryError("crypto_ledger", "The ledger was replaced.", 409)
        before = self._state(db)
        if before.version != state.version:
            raise Changed
        if state.holds.reasons & LEAVING and state.left_since is None:
            state = state.model_copy(update={"left_since": now})
        gone = before.holds.reasons - state.holds.reasons
        for kind, names in (
            ("hold", state.holds.reasons - before.holds.reasons),
            ("lifted", gone),
        ):
            if names:
                self._log(db, kind, ", ".join(sorted(names)), now)
        state = state.model_copy(update={"version": state.version + 1})
        db.execute("UPDATE state SET value=?", (encode(state.wire()),))
        return state

    @staticmethod
    def _log(db: sqlite3.Connection, kind: str, detail: str, now: datetime) -> None:
        db.execute(
            "INSERT INTO event(at, kind, detail) VALUES(?,?,?)",
            (now.isoformat(), kind, detail),
        )

    def save(
        self, state: State, now: datetime, *, mark: bool = False, note: str = ""
    ) -> State:
        with self._write() as db:
            state = self._save(db, state, now)
            if mark:
                slot = int(now.timestamp()) // MARK * MARK
                db.execute(
                    "INSERT OR IGNORE INTO mark VALUES(?,?,?)",
                    (slot, state.total, state.high),
                )
            if note:
                self._log(db, "note", note, now)
        return state

    def waiting(self) -> Ticket | None:
        """Return the one order whose result is not known."""
        with self._open() as db:
            return self._waiting(db)

    @staticmethod
    def _waiting(db: sqlite3.Connection) -> Ticket | None:
        row = db.execute(
            f"SELECT {_TICKET} FROM orders WHERE result IS NULL"  # noqa: S608
        ).fetchone()
        if row is None:
            return None
        return _ticket(row)

    def lost(self) -> list[Ticket]:
        """Return orders that were never found. Their money stays set aside."""
        with self._open() as db:
            rows = db.execute(
                f"SELECT {_TICKET} FROM orders"  # noqa: S608
                " WHERE result='absent' ORDER BY number"
            ).fetchall()
        return [_ticket(row) for row in rows]

    def spent(self, week: date) -> dict[str, Decimal]:
        """Return the dollars paid for each coin since a week's decision."""
        with self._open() as db:
            rows = db.execute(
                "SELECT pair, filled, price FROM orders"
                " WHERE week=? AND side='buy' AND result='done'",
                (week.isoformat(),),
            ).fetchall()
        total: dict[str, Decimal] = {}
        for pair, filled, price in rows:
            cost = Decimal(filled) * Decimal(price)
            total[pair] = total.get(pair, ZERO) + cost
        return total

    def client(self) -> str:
        """Name the next order. A name is never used twice in a campaign."""
        with self._open() as db:
            (count,) = db.execute("SELECT count(*) FROM orders").fetchone()
        return f"fc-{self.campaign.identity[:16]}-{count + 1:06d}"

    def sendable(self, order: Order, clock: Callable[[], datetime]) -> bool:
        """Check once more after the claim, in one reading, just before sending."""
        with self._open() as db:
            db.execute("BEGIN")
            reasons = self._state(db).holds.reasons
            row = db.execute(
                f"SELECT {_TICKET}, expires FROM orders"  # noqa: S608
                " WHERE result IS NULL"
            ).fetchone()
            db.execute("COMMIT")
        return (
            row is not None
            and _ticket(row[:-1]).order == order
            and not (reasons if order.side == "buy" else reasons & FROZEN)
            # Reading the ledger can take a while, so look at the clock last.
            and clock() < datetime.fromisoformat(row[-1])
        )

    def heard(self, fill: Fill) -> None:
        """Remember a report of an open order, to notice if a later one differs."""
        with self._write() as db:
            db.execute(
                "UPDATE orders SET broker_id=?, filled=?"
                " WHERE client=? AND (result IS NULL OR result='absent')",
                (fill.broker_id, f"{fill.quantity:f}", fill.order.client),
            )

    def claim(
        self,
        state: State,
        order: Order,
        week: date,
        leaving: bool,
        now: datetime,
        expires: datetime,
    ) -> None:
        """Save an order before it is sent, unless anything changed since the check."""
        with self._write() as db:
            self._save(db, state, now)
            db.execute(
                "INSERT INTO orders(client, at, week, pair, side, quantity,"
                " limit_price, leaving, expires) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    order.client,
                    now.isoformat(),
                    week.isoformat(),
                    order.pair,
                    order.side,
                    f"{order.quantity:f}",
                    f"{order.limit:f}",
                    leaving,
                    expires.isoformat(),
                ),
            )

    def settle(
        self,
        state: State,
        results: list[tuple[Ticket, Fill | None]],
        now: datetime,
    ) -> State:
        """Record results with the holdings that prove them, all or none."""
        with self._write() as db:
            state = self._save(db, state, now)
            for ticket, fill in results:
                self._result(db, ticket, fill, now)
        return state

    @staticmethod
    def _result(
        db: sqlite3.Connection, ticket: Ticket, fill: Fill | None, now: datetime
    ) -> None:
        db.execute(
            "UPDATE orders SET result=?, filled=?, price=?, broker_id=?, settled=?"
            " WHERE client=? AND (result IS NULL OR result='absent')",
            (
                "done" if fill else "absent",
                f"{fill.quantity:f}" if fill else "0",
                f"{fill.price:f}" if fill else "0",
                fill.broker_id if fill else None,
                now.isoformat(),
                ticket.order.client,
            ),
        )

    def resting(
        self, week: date, leaving: bool, now: datetime
    ) -> frozenset[tuple[str, str]]:
        """Name the coins and sides, buy or sell, to leave alone for now.

        A sale tried often enough may be tried again after a pause. An order that was
        never found could still arrive. Such a purchase is not repeated in the whole
        campaign, and such a sale not in that week. A lost purchase never stops a sale.
        Leaving is the exception, because the provider refuses to sell more than is
        held.
        """
        lost = {("buy", t.order.pair) for t in self.lost() if t.order.side == "buy"}
        with self._open() as db:
            rows = db.execute(
                "SELECT pair, side, count(*), max(at), sum(result='absent') FROM orders"
                " WHERE week=? AND leaving=? GROUP BY pair, side",
                (week.isoformat(), leaving),
            ).fetchall()
        pause = timedelta(seconds=MARK)
        return frozenset(() if leaving else lost) | frozenset(
            (side, pair)
            for pair, side, count, last, absent in rows
            if (absent and not leaving)
            or count >= TRIES
            and (side == "buy" or now - datetime.fromisoformat(last) < pause)
        )

    def week(self) -> Week | None:
        """Return the latest decision."""
        with self._open() as db:
            return self._week(db)

    @staticmethod
    def _week(db: sqlite3.Connection) -> Week | None:
        row = db.execute(
            "SELECT monday, goals, most FROM week ORDER BY monday DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        amounts, most = (
            {pair: Decimal(value) for pair, value in decode(blob).items()}
            for blob in row[1:]
        )
        return Week(date.fromisoformat(row[0]), amounts, most)

    def decide(
        self,
        state: State,
        week: Week,
        shares: dict[str, float],
        evidence: str,
        now: datetime,
    ) -> State:
        """Save one decision for a Monday. A second one for the same day fails."""
        with self._write() as db:
            state = self._save(db, state, now)
            db.execute(
                "INSERT INTO week VALUES(?,?,?,?,?,?,?)",
                (
                    week.monday.isoformat(),
                    now.isoformat(),
                    state.total,
                    encode(shares),
                    encode({pair: f"{n:f}" for pair, n in week.goals.items()}),
                    encode({pair: f"{n:f}" for pair, n in week.most.items()}),
                    evidence,
                ),
            )
        return state


class Prices(Protocol):
    def decide(
        self, pairs: tuple[str, ...], monday: date, *, patient: bool
    ) -> tuple[dict[str, float], str]: ...

    def warm(self, pairs: tuple[str, ...], monday: date) -> bool:
        """Fetch what is already published for a coming Monday. True when done."""


class Machine(Protocol):
    def reading(self, now: datetime, clock_error: timedelta | None) -> host.Reading: ...


@dataclass(slots=True)
class Runner:
    ledger: Ledger
    broker: Broker
    prices: Prices
    machine: Machine
    sender: alerts.Sender
    clock: Callable[[], datetime]
    watch: host.Watch = host.Watch()
    on_battery: bool = False
    woke: bool = False
    warmed: date | None = None  # The Monday whose earlier files are ready.
    # Finished reports of orders once marked absent, until the account agrees.
    found: dict[str, Fill] = field(default_factory=dict)

    def step(self) -> int:
        """Do one thing and return the seconds to wait before the next step."""
        try:
            wait = self._step()
        except Changed:
            return 1  # The owner or an agent changed a hold. Look again.
        self._tell()
        return wait

    def _facts(self, state: State, orders: Orders, now: datetime) -> Facts:
        campaign = self.ledger.campaign
        return Facts(
            market=Market.OPEN,
            reconciled=state.odd_since is None and "restart" not in state.holds.reasons,
            flat=not any(Decimal(a.quantity) for a in state.coins.values()),
            orders=orders,
            mandate_current=campaign.start <= now.date() <= campaign.last,
            style=Style.HELD,
        )

    def _step(self) -> int:
        state, ticket = self.ledger.state(), self.ledger.waiting()
        campaign = self.ledger.campaign
        # Do this before the account is read. An order must follow that reading within
        # seconds, however slowly these answers come.
        state, agreed = self._look_back(state)
        now = self.clock()
        if not agreed:
            return self._freeze(state, now, CONTRADICTION)
        fill = view = None
        try:
            if ticket:
                fill = self.broker.find(ticket.order.client)
                # Save it at once, because reading the account can fail after this.
                self._agrees(ticket, [fill])
            view = self.broker.view(campaign.pairs)
        except Unavailable:
            view = None
        state = self._check_host(state, view, now)
        if view is None:
            if "data" not in state.holds.reasons:
                state = replace_holds(state, fault(state.holds, "data"))
            self.ledger.save(state.model_copy(update={"stepped": now}), now)
            return BUSY if ticket else IDLE
        state = state.model_copy(update={"stepped": now})
        lost = self.ledger.lost()
        ours = {t.order.client for t in lost}
        if ticket:
            ours.add(ticket.order.client)
        if (
            view.account != campaign.account
            or view.blocked
            or view.foreign
            or set(view.working) - ours
        ):
            return self._freeze(state, now, "The account shows something not ours.")
        if any(self._agrees(old, _listed(view, old)) is None for old in lost):
            return self._freeze(state, now, CONTRADICTION)
        late = [(t, self.found[t.order.client]) for t in lost if self._found(t)]
        if ticket:
            return self._settle(state, ticket, fill, late, view, now)
        book = settle(state.book(), view)
        if self._arrived(state, view, late, now):
            return 1
        if book is None or view.working:
            state = state.model_copy(update={"odd_since": state.odd_since or now})
            if state.odd_since and now - state.odd_since >= GIVE_UP:
                return self._freeze(state, now, "Holdings do not match the ledger.")
            self.ledger.save(state, now)
            return BUSY
        state = _hold_book(state, book)
        return self._trade(self._value(state, view, now), view, now)

    def _found(self, ticket: Ticket) -> bool:
        return ticket.order.client in self.found

    def _look_back(self, state: State) -> tuple[State, bool]:
        """Ask again about a few orders that were never found, each in its turn.

        There can be many after a bad connection, so a step asks about five at most.
        The ledger says who was last, so a restart cannot keep missing the others.
        A finished report is final, so keep it until the account agrees.
        """
        lost = [t for t in self.ledger.lost() if not self._found(t)]
        after = [t for t in lost if t.order.client > state.looked]
        turn = [*after, *(t for t in lost if t not in after)][:LOOKUPS]
        for ticket in turn:
            client = ticket.order.client
            # Count a failed turn too, or one bad answer would hold up all the others.
            state = state.model_copy(update={"looked": client})
            try:
                report = self.broker.find(client)
            except Unavailable:
                break  # The account may still answer.
            agrees = self._agrees(ticket, [report])
            if agrees is None:
                return state, False
            if agrees and report is not None and report.done:
                self.found[client] = report
        return state, True

    def _agrees(self, ticket: Ticket, reports: Sequence[Fill | None]) -> bool | None:
        """Compare an order's reports, oldest first, with each other and the ledger.

        None means they are about something else. False means the filled amount went
        down: an old answer or a wrong one, so do nothing with the order for now.
        """
        seen = [report for report in reports if report is not None]
        ids = {report.broker_id for report in seen} | {ticket.broker_id} - {None}
        if len(ids) > 1 or any(report.order != ticket.order for report in seen):
            return None
        if not seen:
            return True
        most = max(seen, key=lambda report: report.quantity)
        if most.quantity > ticket.filled or ticket.broker_id is None:
            self.ledger.heard(most)
        amounts = [ticket.filled, *(report.quantity for report in seen)]
        return amounts == sorted(amounts)

    def _arrived(
        self,
        state: State,
        view: View,
        found: list[tuple[Ticket, Fill]],
        now: datetime,
    ) -> bool:
        """See whether orders that were never found explain the difference.

        Two can finish between one look and the next, so take them together.
        """
        if view.working or not found:
            return False
        book = settle(state.book(), view, *((t.order, f) for t, f in found))
        if book is None:
            return False
        state = _hold_book(state, book).model_copy(update={"looks": 0, "sold": False})
        self.ledger.settle(self._value(state, view, now), [*found], now)
        return True

    def _check_host(self, state: State, view: View | None, now: datetime) -> State:
        self.watch, verdict = host.assess(
            self.watch if self.watch.last else host.Watch(state.stepped),
            # The view took time to read, so compare clocks after it.
            self.machine.reading(now, view.at - self.clock() if view else None),
            state.holds.revision,
        )
        self.on_battery, self.woke = verdict.on_battery, verdict.interrupted
        if not verdict.ready and "host" in state.holds.reasons:
            if not verdict.interrupted or "restart" in state.holds.reasons:
                return state  # Already held. Do not log it every minute.
        facts = self._facts(state, Orders.UNKNOWN, now)
        return replace_holds(state, host.apply(state.holds, facts, verdict, now))

    def _freeze(self, state: State, now: datetime, why: str) -> int:
        if not state.holds.reasons & FROZEN:
            state = replace_holds(state, limit(state.holds, "untrusted"))
            self.ledger.save(state, now, note=why)
        else:
            self.ledger.save(state, now)
        return IDLE

    def _settle(
        self,
        state: State,
        ticket: Ticket,
        fill: Fill | None,
        late: list[tuple[Ticket, Fill]],
        view: View,
        now: datetime,
    ) -> int:
        """Finish with an order only when its report and the account agree."""
        agrees = self._agrees(ticket, [fill, *_listed(view, ticket)])
        if agrees is None:
            return self._freeze(state, now, CONTRADICTION)
        age = now - ticket.at
        if not agrees:
            if age >= GIVE_UP:
                return self._freeze(state, now, "An order's filled amount went down.")
            self.ledger.save(state, now)
            return BUSY
        looks = 0 if fill or view.working else state.looks + 1
        state = state.model_copy(update={"looks": looks})
        working = bool(view.working) or (fill is not None and not fill.done)
        if fill and not fill.done and age >= CANCEL_AFTER:
            try:
                self.broker.cancel(fill.broker_id)
            except (Uncertain, Unavailable):
                pass  # The next step looks again. It proves nothing either way.
        # It was never reported at all, by the reply, a lookup or the list.
        unknown = ticket.broker_id is None and not fill and not _listed(view, ticket)
        gone = unknown and age >= ABSENT_AFTER and looks >= ABSENT_LOOKS
        if not working and (fill or gone):
            known = [(ticket, fill)] if fill else []
            book = settle(state.book(), view, *((t.order, f) for t, f in known))
            if book is not None:
                state = _hold_book(state, book).model_copy(
                    update={"looks": 0, "sold": False}
                )
                state = self._value(state, view, now)
                self.ledger.settle(state, [(ticket, fill)], now)
                return 1
            if late and self._arrived(state, view, [*known, *late], now):
                return 1
        if age >= GIVE_UP:
            return self._freeze(state, now, "An order could not be settled.")
        self.ledger.save(state, now)
        return BUSY

    def _value(self, state: State, view: View, now: datetime) -> State:
        """Update the value, the highest value and the loss limit.

        A high or a low counts once two separate readings show it, because one wrong
        price would otherwise sell everything. Readings are separate if every coin
        held has a newer quote, or if a minute has passed.
        """
        campaign = self.ledger.campaign
        cash = campaign.capital + view.cash - Decimal(state.start_cash)
        total = equity(cash, view)
        if total is None:
            return state
        update: dict[str, object] = {"total": f"{total:f}", "valued": now}
        high, holds, last = Decimal(state.high), state.holds, state.checked
        quotes = {
            pair: coin.quoted_at
            for pair, coin in view.coins.items()
            if coin.quantity and coin.quoted_at is not None
        }
        # After a trade the total covers other coins, so start a new pair of readings.
        same = quotes.keys() == state.quoted.keys()
        separate = (
            last is None
            or now - last >= SEPARATE
            or all(q > state.quoted[p] for p, q in quotes.items() if same)
        )
        if separate or not same:
            if same:
                high = max(high, min(total, Decimal(state.checked_total)))
            low = self._low(high, total)
            if low and state.low and same and "loss" not in holds.reasons:
                holds = limit(holds, "loss")
            update |= {
                "high": f"{high:f}",
                "low": low,
                "checked": now,
                "quoted": quotes,
                "checked_total": f"{total:f}",
            }
        return replace_holds(state, holds).model_copy(update=update)

    def _low(self, high: Decimal, total: Decimal) -> bool:
        campaign = self.ledger.campaign
        return (high - total) * 100 >= campaign.loss_pct * campaign.capital

    def _trade(self, state: State, view: View, now: datetime) -> int:
        campaign, ledger = self.ledger.campaign, self.ledger
        cash = campaign.capital + view.cash - Decimal(state.start_cash)
        valued = equity(cash, view) is not None
        leaving = bool(state.holds.reasons & LEAVING)
        sold = all(coin.quantity < coin.minimum for coin in view.coins.values())
        state = state.model_copy(update={"sold": sold})
        facts = self._facts(state, Orders.NONE, now)
        for cause in ("restart", "data"):
            # Only now has a whole step read the account and agreed with it.
            if cause in state.holds.reasons and (cause == "restart" or valued):
                facts = replace(facts, reconciled=True)
                holds = recover(state.holds, facts, cause, state.holds.revision)
                state = replace_holds(state, holds)
        if not valued and "data" not in state.holds.reasons:
            state = replace_holds(state, fault(state.holds, "data"))
        suspect = self._low(Decimal(state.high), Decimal(state.total))
        if valued and suspect and not leaving:
            ledger.save(state, now)
            return BUSY  # Look again before believing one low price.
        state = ledger.save(state, now, mark=valued)
        week, today = ledger.week(), now.date()
        monday = campaign.decision_day(today)
        if (
            today == monday
            and valued
            and facts.mandate_current
            and not leaving
            and not state.holds.reasons & FROZEN
            and (week is None or week.monday != monday)
        ):
            week = self._decide(state, view, monday, now) or week
            state = ledger.state()
        if week is None and not leaving:
            return self._idle(today)
        nothing = dict.fromkeys(campaign.pairs, ZERO)
        goal = nothing if leaving or not week else week.goals
        # Money from a sale may still owe its fee, and a purchase that was never
        # found may still arrive. Do not spend either.
        owed = state.cash.held().room + sum(
            t.order.quantity * t.order.limit
            for t in ledger.lost()
            if t.order.side == "buy"
        )
        spend = min(cash - owed, view.buying_power or ZERO)
        allowed = permissions(state.holds, self._facts(state, Orders.NONE, now))
        since = week.monday if week else monday
        choice = pick(
            goal,
            view,
            most=week.most if week else nothing,
            spent=ledger.spent(since),
            total=Decimal(state.total),
            cash=spend,
            buy=allowed.buy and valued and since == today,
            sell=allowed.sell,
            leaving=leaving,
            skip=ledger.resting(since, leaving, now),
        )
        if choice is None:
            return IDLE if leaving else self._idle(today)
        order = Order(ledger.client(), *choice)

        def claim() -> None:
            """Check again whatever can expire while connecting, then save."""
            then, quoted = self.clock(), view.coins[order.pair].quoted_at
            expires = now + CLAIM_AGE
            if quoted is not None:  # pick() needed a quote, so there is one.
                expires = min(expires, quoted + QUOTE_AGE)
            if order.side == "buy":
                midnight = datetime.combine(since, time(), UTC) + timedelta(days=1)
                expires = min(expires, midnight)
            if not now <= then < expires:
                raise Changed
            ledger.claim(state, order, since, leaving, then, expires)

        try:
            report = self.broker.submit(order, claim)
        except (Uncertain, Unavailable):
            return BUSY  # The ledger knows if it was claimed. The next step looks.
        if report is not None:
            ledger.heard(report)  # It settles nothing, but later ones must agree.
        return BUSY

    def _idle(self, today: date) -> int:
        """Use a Sunday step with nothing to trade to fetch files for Monday."""
        coming = today + timedelta(days=1)
        if coming.weekday() == 0 and self.warmed != coming:
            if self.prices.warm(self.ledger.campaign.coins, coming):
                self.warmed = coming
        return IDLE

    def _decide(
        self, state: State, view: View, monday: date, now: datetime
    ) -> Week | None:
        campaign, patient = self.ledger.campaign, now.hour < PATIENCE
        try:
            found, evidence = self.prices.decide(
                campaign.coins, monday, patient=patient
            )
        except NotReady:
            return None
        if self.clock().date() != monday:
            return None  # The files took until Tuesday, so this week is missed.
        shares = {pair_of(coin): share for coin, share in found.items()}
        total = Decimal(state.total)
        top = 1.0 if campaign.daily else 0.1
        amounts = goals(shares, total, view, patient=patient, top=top)
        if amounts is None:
            return None
        if campaign.daily:
            # Nearly all of it is held already, so do not trade a little every day.
            for pair, amount in amounts.items():
                held = view.coins[pair].quantity
                if amount and held >= amount * FULL:
                    amounts[pair] = held
        most = {pair: Decimal(repr(share)) * total for pair, share in shares.items()}
        week = Week(monday, amounts, most)
        self.ledger.decide(state, week, shares, evidence, now)
        return week

    def _tell(self) -> None:
        """Report problems after the step is saved, so a slow message delays nothing."""
        now = self.clock()
        state, ticket = self.ledger.state(), self.ledger.waiting()
        lost = ticket is not None and now - ticket.at >= ABSENT_AFTER
        facts = self._facts(state, Orders.UNKNOWN if lost else Orders.NONE, now)
        active = alerts.problems(
            state.holds,
            facts,
            trader_silent=False,
            on_battery=self.on_battery,
            woke=self.woke,
            exit_late=exit_late(state, now),
        )
        log, outcome = alerts.report(state.alerts, active, now, self.sender)
        missed = missed_week(self.ledger.campaign, state, self.ledger.week(), now)
        told = state.told_missed
        if missed is not None and missed != told:
            try:
                daily = self.ledger.campaign.daily
                self.sender.send(MISSED_DAY if daily else MISSED)
                told = missed
            except Exception:  # noqa: BLE001
                outcome = alerts.Outcome.FAILED  # Tried again on the next step.
        if "alerts" in state.holds.reasons and outcome is alerts.Outcome.NOT_DUE:
            outcome = alerts.check(self.sender)
        holds = state.holds
        if outcome is not alerts.Outcome.FAILED or "alerts" not in holds.reasons:
            holds = alerts.settle(holds, facts, outcome, holds.revision)
        if (log, holds, told) != (state.alerts, state.holds, state.told_missed):
            try:
                updated = replace_holds(state, holds).model_copy(
                    update={"alerts": log, "told_missed": told}
                )
                note = f"missed {told}" if told != state.told_missed else ""
                self.ledger.save(updated, now, note=note)
            except Changed:
                pass  # The next step reports again.


def exit_late(state: State, now: datetime) -> bool:
    """Say whether an exit has taken an hour and something may still be held."""
    since = state.left_since
    held = not state.sold and any(Decimal(a.quantity) for a in state.coins.values())
    return since is not None and now - since >= LEAVE_LATE and held


def missed_week(
    campaign: Campaign, state: State, week: Week | None, now: datetime
) -> date | None:
    """Return this week's Monday, or yesterday, if it passed without a decision."""
    monday = now.date() - timedelta(days=1 if campaign.daily else now.weekday())
    if (
        now.date() == monday
        or not campaign.start <= monday <= campaign.last
        or state.holds.reasons & (LEAVING | FROZEN)
        or (week is not None and week.monday >= monday)
    ):
        return None
    return monday


def _listed(view: View, ticket: Ticket) -> list[Fill]:
    return [r for r in view.reports if r.order.client == ticket.order.client]


def replace_holds(state: State, holds: Holds) -> State:
    return state.model_copy(update={"holds": holds})


def _hold_book(state: State, book: Book) -> State:
    return state.model_copy(
        update={
            "cash": Amounts.of(book.cash),
            "coins": {pair: Amounts.of(held) for pair, held in book.coins.items()},
            "odd_since": None,
        }
    )


def ask(ledger: Ledger, party: Party, request: Command, now: datetime) -> Holds:
    """Apply a pause, exit, freeze or resume from outside the runner."""
    if request not in ("pause", "resume", "exit", "freeze"):
        raise FoundryError("control_refused", "Start a new campaign instead.", 409)
    for _ in range(20):
        state = ledger.state()
        facts = Facts(Market.OPEN, False, False, Orders.UNKNOWN, True, Style.HELD)
        holds = command(state.holds, facts, party, request, state.holds.revision)
        try:
            ledger.save(
                replace_holds(state, holds), now, note=f"{party.name}: {request}"
            )
        except Changed:
            continue
        return holds
    raise FoundryError("control_busy", "The ledger stayed busy. Ask again.", 409)
