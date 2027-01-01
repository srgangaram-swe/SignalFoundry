"""Start, run and control a crypto paper campaign on this Mac.

Nothing runs unless the owner's campaign file exists and names this exact code.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import pwd
import queue
import re
import signal
import sqlite3
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from typing import Final

from signal_foundry.boundary import (
    FoundryError,
    code_identity,
    decode,
    private_directory,
    read_file,
)
from signal_foundry.trading.alpaca import Credentials, credentials
from signal_foundry.trading.control.host import Reading
from signal_foundry.trading.control.state import Party, fault
from signal_foundry.trading.crypto_book import (
    Book,
    Broker,
    Fill,
    Order,
    Unavailable,
    View,
    settle,
)
from signal_foundry.trading.crypto_broker import HTTPS, PaperCrypto
from signal_foundry.trading.crypto_feed import Feed
from signal_foundry.trading.crypto_runner import (
    Campaign,
    Changed,
    Ledger,
    Runner,
    ask,
    exit_late,
    missed_week,
    replace_holds,
)

SILENT_AFTER: Final = timedelta(minutes=10)
BLIND_AFTER: Final = timedelta(hours=1)
STEP_LIMIT: Final = 140  # Seconds. Then the system ends this process, safely.
ENDED: Final = frozenset({"exit", "loss", "freeze", "untrusted"})
# One place for this Mac account, whichever copy of the code runs. A choice of folder
# would let one approval start two campaigns on the same paper account. The login
# record names it, because a program can be started with another $HOME.
HOME: Final = (
    Path(pwd.getpwuid(os.getuid()).pw_dir) / ".signal-foundry" / "crypto-paper"
)
# The approval covers the code that runs, so hash the package this process loaded
# and not a folder that somebody names.
RUNNING: Final = Path(__file__).resolve().parents[2]
ACTIONS: Final = ("new", "run", "status", "watch", "pause", "resume", "exit", "freeze")


def _now() -> datetime:
    return datetime.now(UTC)


Price = tuple[str, str, str, str, str]


class Archive:
    """Keep every price that was read, in a file and a thread of its own.

    Nothing waits for this and no decision reads it, so a slow, full or broken file
    cannot hold up a sale. A write that fails is told once. A write that never ends
    cannot tell anyone, so ``status`` and ``watch`` look at the age of the file.
    """

    def __init__(self, path: Path, warn: Callable[[str], None]) -> None:
        self._path = path
        self._warn = warn
        self._work: queue.Queue[list[Price] | threading.Event] = queue.Queue(10_000)
        self._told = False
        self._thread: threading.Thread | None = None
        self.lost = 0  # Readings that never reached the queue.
        self._failed = 0  # Readings the file refused. The owner may not know yet.

    def add(self, view: View, seen: datetime) -> None:
        """``seen`` is when the answer reached us, not the provider's own time."""
        rows = [
            (pair, c.quoted_at.isoformat(), str(c.bid), str(c.ask), seen.isoformat())
            for pair, c in view.coins.items()
            if c.quoted_at and c.bid is not None and c.ask is not None
        ]
        if not rows:
            return  # Writing nothing would make the file look fresh.
        try:
            if self._thread is None:
                thread = threading.Thread(target=self._run, daemon=True)
                thread.start()
                self._thread = thread
            self._work.put_nowait(rows)
        except (RuntimeError, queue.Full):  # No thread to be had, or a stuck file.
            self.lost += 1

    def finish(self, seconds: float) -> bool:
        """Wait a little for the file, and say whether every reading was handled.

        Only a command that is about to end needs this.
        """
        if self._thread is None:
            return not self.lost
        done = threading.Event()
        try:
            self._work.put_nowait(done)
        except queue.Full:
            return False
        return done.wait(seconds) and not self.lost and not self._failed

    def _run(self) -> None:
        while True:
            item = self._work.get()
            if isinstance(item, threading.Event):
                item.set()
                continue
            try:
                self._save(item)
            except Exception:
                self._failed += 1
                self._tell()

    def _save(self, rows: list[Price]) -> None:
        if not self._path.exists():  # Its age must show the last price that was kept.
            self._path.touch(mode=0o600)
        with closing(sqlite3.connect(self._path, timeout=5)) as db, db:
            # A corrected price for the same time is a row of its own.
            db.execute(
                "CREATE TABLE IF NOT EXISTS quote(pair TEXT NOT NULL,"
                " at TEXT NOT NULL, bid TEXT NOT NULL, ask TEXT NOT NULL,"
                " seen TEXT NOT NULL, PRIMARY KEY(pair, at, bid, ask))"
                " STRICT, WITHOUT ROWID"
            )
            db.executemany("INSERT OR IGNORE INTO quote VALUES(?,?,?,?,?)", rows)

    def _tell(self) -> None:
        if self._told:
            return
        self._told = True
        try:
            self._warn(
                "Signal Foundry PAPER\n\nPrices are not being archived."
                " Trading goes on."
            )
        except Exception:
            self._told = False  # Try again with the next price.


class Paper:
    """Alpaca's paper account. Every call gets its own short-lived connection."""

    def __init__(
        self,
        ledger: Ledger | None = None,
        transport: Callable[..., HTTPS] = HTTPS,
        clock: Callable[[], datetime] = _now,
        archive: Archive | None = None,
    ) -> None:
        self._archive = archive
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._keys: Credentials | None = None

    def _web(self, **bound: object) -> PaperCrypto:
        """Read the keys once. Every step checks the account they belong to."""
        if self._keys is None:
            try:
                self._keys = credentials()
            except FoundryError as exc:
                raise Unavailable("crypto_keys") from exc
        return PaperCrypto(self._transport(self._nothing, keys=self._keys, **bound))

    def _stopped(self, order: Order) -> bool:
        """Check the ledger once more, after the claim and just before sending."""
        ledger = self._ledger
        return ledger is None or not ledger.sendable(order, self._clock)

    @staticmethod
    def _nothing() -> None:
        """A step makes about 12 requests at most and then waits.

        The provider allows 200 a minute.
        """

    def view(self, pairs: tuple[str, ...]) -> View:
        view = self._web().view(pairs)
        if self._archive:
            self._archive.add(view, self._clock())
        return view

    def find(self, client: str) -> Fill | None:
        return self._web().find(client)

    def submit(self, order: Order, claim: Callable[[], None]) -> Fill:
        web = self._web(intent=order, stopped=lambda: self._stopped(order))
        return web.submit(order, claim)

    def cancel(self, broker_id: str) -> None:
        # Repeating a cancel is harmless, so it needs no claim of its own.
        web = self._web(cancel_id=broker_id, cancel_claim=self._nothing)
        web.cancel(broker_id)


class Mac:
    """Hold off sleep while this process lives, and read the power source."""

    def __init__(self) -> None:
        self._awake = subprocess.Popen(
            ["/usr/bin/caffeinate", "-is", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def reading(self, now: datetime, clock_error: timedelta | None) -> Reading:
        try:
            power = subprocess.run(
                ["/usr/bin/pmset", "-g", "batt"],
                capture_output=True,
                timeout=5,
                check=False,
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            power = b""
        return Reading(
            at=now,
            mains_power=b"'AC Power'" in power,
            sleep_blocked=self._awake.poll() is None,
            online=clock_error is not None,
            clock_error=clock_error,
        )


class Banner:
    """Show a notification on this Mac. It proves display, not that anyone saw it."""

    def send(self, text: str) -> None:
        # The text is an argument, never part of the script.
        script = (
            "on run argv\n"
            "display notification (item 1 of argv) with title (item 2 of argv)"
            ' sound name "Basso"\nend run'
        )
        subprocess.run(
            ["/usr/bin/osascript", "-e", script, text, "Signal Foundry"],
            capture_output=True,
            timeout=10,
            check=True,
        )


def new(
    folder: Path, approval: Path, broker: Broker, code: str, now: datetime
) -> Ledger:
    """Create a ledger using an already supplied broker."""
    return _new(folder, approval, lambda: broker, code, now)


def _new(
    folder: Path,
    approval: Path,
    make_broker: Callable[[], Broker],
    code: str,
    now: datetime,
) -> Ledger:
    """Request one client only after the approval and local ledger checks pass."""
    campaign = Campaign.model_validate(decode(read_file(approval, 16_384)))
    if campaign.code != code:
        raise FoundryError("crypto_code", "The approval names other code.", 409)
    if campaign.last < now.date():
        raise FoundryError("crypto_dates", "That campaign has already ended.", 409)
    private_directory(folder, create=True)
    path = folder / "ledger.sqlite"
    with _alone(folder):
        old = Ledger(path) if path.exists() else None
        if old and not _finished(old, now):
            raise FoundryError(
                "crypto_active", "Exit or finish the present campaign first.", 409
            )
        kept = folder / f"ledger-{campaign.identity[:16]}.sqlite"
        if kept.exists() or (old and old.campaign == campaign):
            raise FoundryError("crypto_used", "That approval was already used.", 409)
        try:
            broker = make_broker()
            before = _handover(old, campaign, broker) if old else None
            view = broker.view(campaign.pairs)
        except Unavailable as exc:
            raise FoundryError(
                "crypto_start", "The account cannot be read.", 503
            ) from exc
        draft = folder / "draft.sqlite"
        draft.unlink(missing_ok=True)
        Ledger.create(draft, campaign, view, now, before)
        if old:
            path.rename(folder / f"ledger-{old.campaign.identity[:16]}.sqlite")
        draft.rename(path)
    return Ledger(path)


def _finished(ledger: Ledger, now: datetime) -> bool:
    """Ended or stopped for good, with no order that could still turn up.

    An order here fills at once or not at all, but news of it can be late. A day is
    an assumption about that delay, not something Alpaca promises.
    """
    state = ledger.state()
    over = now.date() > ledger.campaign.last or bool(state.holds.reasons & ENDED)
    ticket = ledger.waiting()
    unsure = [*ledger.lost(), *([ticket] if ticket else [])]
    return over and all(now - t.at >= timedelta(days=1) for t in unsure)


def _handover(old: Ledger, campaign: Campaign, broker: Broker) -> Book | None:
    """Check the last campaign against the account once more, and return its end."""
    if campaign.account != old.campaign.account:
        return None  # Nothing from another account can reach this one.
    ticket = old.waiting()
    unsure = [*old.lost(), *([ticket] if ticket else [])]
    found = any(broker.find(t.order.client) is not None for t in unsure)
    book = settle(old.state().book(), broker.view(old.campaign.pairs))
    if found or book is None:
        raise FoundryError(
            "crypto_unsettled", "Run the last campaign until it agrees.", 409
        )
    return book


@contextmanager
def _alone(folder: Path) -> Iterator[None]:
    with (folder / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise FoundryError("crypto_running", "It is already running.", 409) from exc
        yield


def run(
    folder: Path,
    code: str,
    build: Callable[[Ledger], Runner],
    *,
    sleep: Callable[[float], None] = time.sleep,
    steps: int | None = None,
) -> None:
    """Step until stopped. A lock on the folder keeps out a second copy."""
    private_directory(folder)
    with _alone(folder):  # Read it under the lock, or ``new`` could replace it.
        ledger = Ledger(folder / "ledger.sqlite")
        if ledger.campaign.code != code:
            raise FoundryError("crypto_code", "This campaign runs other code.", 409)
        runner = build(ledger)
        while True:  # Buying waits until one whole step agrees with the account.
            state = ledger.state()
            try:
                ledger.save(
                    replace_holds(state, fault(state.holds, "restart")), runner.clock()
                )
                break
            except Changed:
                continue
        done = 0
        while steps is None or done < steps:
            # A stuck connection cannot hold up the loss limit for long. A kill at
            # any point is safe, and whatever started this process starts it again.
            signal.alarm(STEP_LIMIT)
            wait = runner.step()
            signal.alarm(0)
            sleep(wait)
            done += 1


def _archived(folder: Path, now: datetime) -> int | None:
    """Return the seconds since a new price was archived, or None if unknown."""
    try:
        file = (folder / "quotes.sqlite").stat()
    except OSError:
        return None
    age = int(now.timestamp() - file.st_mtime)
    # A time in the future means that the clock was moved, so it proves nothing.
    kept = stat.S_ISREG(file.st_mode) and file.st_size > 0
    return age if kept and age >= 0 else None


def watch_archive(folder: Path, start: date, sender: Banner, now: datetime) -> None:
    """Say once that prices stopped being archived, and again only after a recovery."""
    age, told = _archived(folder, now), folder / "quotes.told"
    if age is None and now < datetime(
        start.year, start.month, start.day, 1, tzinfo=UTC
    ):
        return  # Not an hour into the campaign, so nothing is late yet.
    if age is not None and age < 3600:
        with suppress(OSError):
            told.unlink(missing_ok=True)
    elif not told.exists():
        sender.send(
            "Signal Foundry PAPER\n\nNo price was archived for an hour, or the "
            "archive is missing. Trading goes on."
        )
        with suppress(OSError):  # At worst the message comes again.
            told.touch(mode=0o600)


def _reported_amount(text: str) -> Decimal:
    # The broker allows 18 integer and 22 fractional digits per input.
    # Allow sums of ten products in the runner's fixed-point representation.
    if not re.fullmatch(r"-?[0-9]{1,40}(?:\.[0-9]{1,44})?", text):
        raise FoundryError("crypto_ledger", "Invalid amount in the ledger.", 409)
    return Decimal(text)


def status(ledger: Ledger, now: datetime) -> dict[str, object]:
    """Report one local snapshot without an account number."""
    try:
        snapshot = ledger.status_snapshot()
    except (ValueError, InvalidOperation, AttributeError) as exc:
        raise FoundryError("crypto_ledger", "Cannot decode the report.", 409) from exc
    state, week = snapshot.state, snapshot.week
    total = _reported_amount(state.total)
    quantities = {p: _reported_amount(a.quantity) for p, a in state.coins.items()}
    if (
        _reported_amount(state.high) < ledger.campaign.capital
        or quantities.keys() != set(ledger.campaign.pairs)
        or any(q < 0 for q in quantities.values())
    ):
        raise FoundryError("crypto_ledger", "Inconsistent campaign state.", 409)
    age = None if state.stepped is None else int((now - state.stepped).total_seconds())
    capital = ledger.campaign.capital
    return {
        "campaign": ledger.campaign.identity[:12],
        "ends": ledger.campaign.last.isoformat(),
        "holds": sorted(state.holds.reasons),
        "seconds_since_last_step": age,
        "last_valued": state.valued.isoformat() if state.valued else None,
        "started_with": capital,
        "value": state.total,
        "highest": state.high,
        "change_pct": f"{(total / capital - 1) * 100:.2f}",
        "held": sorted(p for p, q in quantities.items() if q),
        "ended": now.date() > ledger.campaign.last,
        "missed_this_week": missed_week(ledger.campaign, state, week, now) is not None,
        "last_decision": week.monday.isoformat() if week else None,
        "order_waiting": snapshot.waiting,
        "orders_never_found": snapshot.absent,
    }


def _recent(then: datetime, now: datetime, limit: timedelta) -> bool:
    return -timedelta(minutes=1) <= now - then <= limit


def watch(ledger: Ledger, sender: Banner, now: datetime) -> bool:
    """Warn if the runner stopped, lost its prices or cannot finish an exit.

    Run this from another timer.
    """
    state = ledger.state()
    # A time in the future means that the clock was moved, so it proves nothing.
    if state.stepped is None or not _recent(state.stepped, now, SILENT_AFTER):
        what = "The crypto trader stopped responding."
    elif state.valued is None or not _recent(state.valued, now, BLIND_AFTER):
        what = "The crypto trader has no usable price for something it holds."
    elif exit_late(state, now):
        what = "An exit has taken over an hour and may not be finished."
    else:
        return False
    sender.send(f"Signal Foundry PAPER\n\n{what}")
    return True


def add(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    desk = commands.add_parser("crypto-paper", help="Weekly crypto rule, paper only")
    desk.add_argument("action", choices=ACTIONS)
    desk.add_argument("--approval", type=Path, help="The owner's campaign file")
    desk.add_argument("--by", help="Who asks: owner, or an agent's name")


def main(
    args: argparse.Namespace,
    connect: Callable[[Ledger | None], Broker] | None = None,
    folder: Path = HOME,
) -> object:
    """Carry out one command. ``connect`` is called only when an account is needed."""
    now = _now()
    if args.action in ("new", "run"):
        archive = Archive(folder / "quotes.sqlite", Banner().send)
        broker = partial(Paper, archive=archive) if connect is None else connect
    if args.action == "new":
        if args.approval is None:
            raise FoundryError("crypto_approval", "Supply --approval FILE.")
        _new(folder, args.approval, lambda: broker(None), code_identity(RUNNING), now)
        if archive.finish(5):
            return {"created": True}
        return {"created": True, "prices_archived": False}  # The campaign stands.
    if args.action == "run":

        def build(ledger: Ledger) -> Runner:
            prices = Feed(folder / "prices")
            return Runner(ledger, broker(ledger), prices, Mac(), Banner(), _now)

        run(folder, code_identity(RUNNING), build)
        return None
    if args.action == "watch":
        try:
            ledger = Ledger(folder / "ledger.sqlite")
            silent = watch(ledger, Banner(), now)
        except Exception as exc:
            # A log alone would tell nobody.
            Banner().send(
                "Signal Foundry PAPER\n\nThe crypto trader's records cannot be read. "
                "It may not be running. Check the Mac, then the account at Alpaca."
            )
            raise FoundryError(
                "crypto_watch", "The ledger cannot be read.", 503
            ) from exc
        if not silent:  # The trader's own trouble comes first.
            watch_archive(folder, ledger.campaign.start, Banner(), now)
        return {"silent": silent}
    ledger = Ledger(folder / "ledger.sqlite", read_only=args.action == "status")
    if args.action == "status":
        return status(ledger, now) | {
            "seconds_since_last_archived_price": _archived(folder, now)
        }
    # This records who asked. It cannot prove it: anyone using this Mac account can
    # type a name.
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.by or ""):
        raise FoundryError("crypto_party", "Add --by owner, or --by with your name.")
    party = Party(role="owner" if args.by == "owner" else "agent", name=args.by)
    return {"holds": sorted(ask(ledger, party, args.action, now).reasons)}
