"""Choose and word alerts for the owner. The caller supplies the sender.

Messages say what happened and what to do. They hold no account number, balance,
price or credential. A failed send is reported to the caller, never hidden, so the
caller can stop purchases.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Final, Literal, Protocol, Self

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from signal_foundry.trading.control.state import (
    Facts,
    Hold,
    Holds,
    Market,
    Mode,
    Orders,
    Style,
    fault,
    mode,
    recover,
)
from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import Instant, Record, Symbol

REPEAT_AFTER: Final = timedelta(minutes=15)
MAX_REPEATS: Final = 10


class Problem(StrEnum):
    """Most urgent first. Messages keep this order."""

    FROZEN = "frozen"
    ORDER = "unresolved_order"
    LATE = "exit_deadline"
    TRADER_SILENT = "trader_silent"
    HELD = "held_after_close"
    UNCONFIRMED = "unconfirmed_after_close"
    LOSS = "loss_limit"
    WOKE = "woke"
    BATTERY = "battery"


WORDS: Final = {
    Problem.FROZEN: (
        "Trading is frozen. It cannot confirm the account or an order, or someone "
        "asked it to freeze. Shares may still be held and an order may still be "
        "working. Check your broker now."
    ),
    Problem.ORDER: (
        "It cannot tell whether an order is still working. It will not send another "
        "until that is settled. Check your broker."
    ),
    Problem.LATE: (
        "An exit passed its deadline and is not confirmed. Shares may still be held. "
        "Check your broker now."
    ),
    Problem.TRADER_SILENT: (
        "The trader stopped responding. Nothing may be selling. Check the Mac, "
        "then your broker."
    ),
    Problem.HELD: (
        "The market is closed and the account is not confirmed flat. Check your "
        "broker. No purchases until you clear this."
    ),
    Problem.UNCONFIRMED: (
        "The market is closed and the account could not be confirmed. Shares are "
        "probably still held, as planned. Check your broker. It will not buy until "
        "the account is confirmed."
    ),
    Problem.LOSS: (
        "A loss limit was reached. Purchases have stopped and an exit was requested. "
        "This does not confirm a sale."
    ),
    Problem.WOKE: (
        "The Mac slept or its clock jumped. Purchases have stopped until the account "
        "is checked."
    ),
    Problem.BATTERY: (
        "The Mac is on battery. Purchases have stopped. Plug it in. This alone does "
        "not sell anything."
    ),
}


class Outcome(StrEnum):
    ACCEPTED = "accepted"  # By the provider. It does not mean delivered or read.
    NOT_DUE = "not_due"  # Nothing was sent, so this proves nothing about alerts.
    FAILED = "failed"


class Sender(Protocol):
    def send(self, text: str) -> None:
        """Return only after the provider accepts the message. Otherwise raise."""


class AlertLog(Record):
    """What reached the provider today. Save it so a restart cannot flood or skip."""

    schema_version: Literal["paper-alerts-2"] = "paper-alerts-2"
    day: date
    reported: tuple[Problem, ...] = Field(default=(), max_length=len(Problem))
    # Still active and already in an accepted message.
    ongoing: tuple[Problem, ...] = Field(default=(), max_length=len(Problem))
    last: Instant | None = None
    repeats: int = Field(default=0, ge=0, le=MAX_REPEATS, strict=True)
    notes: tuple[Literal["open", "close"], ...] = Field(default=(), max_length=2)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len(set(self.reported)) != len(self.reported) or len(set(self.notes)) != len(
            self.notes
        ):
            raise ValueError("Duplicate alert history")
        if len(set(self.ongoing)) != len(self.ongoing) or not (
            set(self.ongoing) <= set(self.reported)
        ):
            raise ValueError("Ongoing problems must have been reported once")
        if bool(self.reported) != (self.last is not None):
            raise ValueError("Alert history and time disagree")
        if self.repeats and not self.reported:
            raise ValueError("Repeats need a reported problem")
        return self


def problems(
    holds: Holds,
    facts: Facts,
    *,
    trader_silent: bool,
    on_battery: bool,
    woke: bool,
    exit_late: bool,
) -> tuple[Problem, ...]:
    unproved = facts.market is Market.CLOSED and not facts.orderly
    found = {
        Problem.FROZEN: mode(holds, facts) is Mode.FROZEN,
        Problem.ORDER: facts.orders is Orders.UNKNOWN,
        Problem.LATE: exit_late,
        Problem.TRADER_SILENT: trader_silent,
        Problem.HELD: unproved and facts.style is Style.SESSION,
        Problem.UNCONFIRMED: unproved and facts.style is Style.HELD,
        Problem.LOSS: "loss" in holds.reasons,
        Problem.WOKE: woke,
        Problem.BATTERY: on_battery and facts.market is not Market.CLOSED,
    }
    return tuple(problem for problem in Problem if found[problem])


def _today(log: AlertLog, now: datetime) -> AlertLog:
    if now.utcoffset() is None:
        raise ValueError("Alert times need an explicit timezone")
    day = now.astimezone(EASTERN).date()
    # A clock moved back a day must not hand out a second allowance.
    return AlertLog(day=day) if day > log.day else log


def due(log: AlertLog, active: tuple[Problem, ...], now: datetime) -> bool:
    """Send the first of each kind at once. Limit everything after that.

    A problem that ended and came back is news, so it does not wait for the spacing.
    It still counts as a repeat, so a loose cable cannot send messages all day.
    """
    log = _today(log, now)
    if set(active) - set(log.reported):
        return True
    if not active or log.last is None or log.repeats >= MAX_REPEATS:
        return False
    returned = bool(set(active) - set(log.ongoing))
    return returned or now - log.last >= REPEAT_AFTER


def report(
    log: AlertLog, active: tuple[Problem, ...], now: datetime, sender: Sender
) -> tuple[AlertLog, Outcome]:
    """Send one message covering every active problem, if one is due.

    Call this on every check, even with no problems, so the log knows when one ends.
    Save the returned log each time. After a failed message the next check tries
    again. A lost reply can cause a duplicate message.
    """
    log = _today(log, now)
    ordered = tuple(problem for problem in Problem if problem in active)
    told = tuple(problem for problem in ordered if problem in log.ongoing)
    seen = log.model_copy(update={"ongoing": told})
    if not due(log, active, now):
        return seen, Outcome.NOT_DUE
    lines = ["Signal Foundry PAPER", *(WORDS[problem] for problem in ordered)]
    if not _accepted(sender, "\n\n".join(lines)):
        return seen, Outcome.FAILED
    fresh = tuple(problem for problem in ordered if problem not in log.reported)
    return (
        AlertLog(
            day=log.day,
            reported=(*log.reported, *fresh),
            ongoing=ordered,
            # Never move back, or a wrong clock could repeat messages early.
            last=max(now, log.last) if log.last else now,
            repeats=log.repeats if fresh else log.repeats + 1,
            notes=log.notes,
        ),
        Outcome.ACCEPTED,
    )


def note(
    log: AlertLog,
    when: Literal["open", "close"],
    holds: Holds,
    facts: Facts,
    now: datetime,
    sender: Sender,
    held: tuple[str, ...] = (),
) -> tuple[AlertLog, Outcome]:
    """Send the morning or evening note once a day, whatever its content."""
    if when not in ("open", "close"):
        raise ValueError("Unknown note")
    log = _today(log, now)
    if when in log.notes:
        return log, Outcome.NOT_DUE
    flat = " flat" if facts.style is Style.SESSION else ""
    if when == "open":
        # A working message is proof that alerts work, so ignore that hold here.
        blockers: list[str] = sorted(holds.reasons - {"alerts"})
        if not facts.mandate_current:
            blockers.append("no current approval")
        if not facts.orderly:
            blockers.append(f"account not confirmed{flat}")
        if facts.market is Market.UNKNOWN:
            blockers.append("market clock not confirmed")
        text = (
            "Ready for today's session. It checks again before every order."
            if not blockers
            else "Not ready. It will not buy. Reasons: " + ", ".join(blockers) + "."
        )
    elif facts.settled:
        text = "Session finished. No shares held and no orders working."
    elif facts.orderly:
        text = "Session finished. Holding shares overnight, as approved. " + (
            "Held: " + ", ".join(held) + ". No orders working."
            if _symbols(held)
            else "No orders working."
        )
    else:
        text = f"Session finished, but the account is not confirmed{flat}. " + (
            "Last known shares: " + ", ".join(held) + ". Check your broker."
            if _symbols(held)
            else "Check your broker."
        )
    if not _accepted(sender, "Signal Foundry PAPER\n\n" + text):
        return log, Outcome.FAILED
    return log.model_copy(update={"notes": (*log.notes, when)}), Outcome.ACCEPTED


def check(sender: Sender) -> Outcome:
    """Send a test after a failure, when no other message is due to prove recovery."""
    sent = _accepted(sender, "Signal Foundry PAPER\n\nAlerts are working again.")
    return Outcome.ACCEPTED if sent else Outcome.FAILED


def settle(holds: Holds, facts: Facts, outcome: Outcome, revision: int) -> Holds:
    """Block purchases after a failed message. Lift that only after a later success.

    Take ``revision`` before sending. A newer hold then keeps its own incident.
    """
    if outcome is Outcome.FAILED:
        return fault(holds, "alerts")
    if (
        outcome is Outcome.ACCEPTED
        and Hold(reason="alerts") in holds.active
        and revision == holds.revision
        and mode(holds, facts) is not Mode.FROZEN
    ):
        return recover(holds, facts, "alerts", revision)
    return holds


def _symbols(held: tuple[str, ...]) -> bool:
    """Outside text must never reach a message, so print only plain symbols."""
    try:
        TypeAdapter(tuple[Symbol, ...]).validate_python(held, strict=True)
    except ValidationError:
        return False
    return 0 < len(held) <= 5


def _accepted(sender: Sender, text: str) -> bool:
    try:
        sender.send(text)
    except Exception:  # noqa: BLE001
        # Any sender fault means the owner may not know. Keep the supervisor alive
        # and let the caller block purchases. Details could contain a phone number.
        return False
    return True
