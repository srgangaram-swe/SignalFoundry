"""Derive one control mode from every active reason to hold back.

Nothing stores a mode. Each pause, exit request, loss limit or fault is a separate
hold, and the strictest one decides. Removing a hold never removes another, so a
restart or a recovered quote cannot undo an exit request.

Every new or repeated hold advances the revision. A request that loosens anything
must name the current revision, so a delayed or replayed one cannot lift a newer hold.

These functions decide what is allowed. They never submit, cancel or read an order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.models import Identifier, Record


class Mode(StrEnum):
    OFF = "off"
    RUNNING = "running"
    PAUSED = "paused"
    EXIT_ONLY = "exit_only"
    FROZEN = "frozen"


class Market(StrEnum):
    """Regular trading hours. A stale, missing or contradictory clock is UNKNOWN."""

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class Orders(StrEnum):
    """What is known about working orders.

    Say OWN only after proving the account and one exact working order that this
    journal submitted. Anything else that might exist is UNKNOWN.
    """

    NONE = "none"
    OWN = "own"
    UNKNOWN = "unknown"


class Style(StrEnum):
    """What the owner approved. Fixed for a whole campaign."""

    SESSION = "session"  # Sell everything before each close.
    HELD = "held"  # Keep a portfolio for days. Nothing sells just because time passed.


Reason = Literal[
    "pause",  # Asked for by one party. That party or the owner lifts it.
    "pauses",  # Too many separate pauses to list. Only the owner lifts it.
    "restart",  # The process started. Reconcile before buying.
    "data",  # A quote, bar or read is stale or missing.
    "alerts",  # No working way to reach the owner.
    "host",  # The computer may sleep, lose power or lose its clock.
    "exit",  # Someone asked to sell everything and stop.
    "loss",  # A loss limit was reached.
    "mandate",  # No approval is in force. Only SESSION sells because of it.
    "overnight",  # The session ended with shares or a working order.
    "freeze",  # Someone asked for no orders at all.
    "untrusted",  # The account, position or an order cannot be proved.
]
Fault = Literal["restart", "data", "alerts", "host"]
Limit = Literal["loss", "mandate", "untrusted"]
Command = Literal["pause", "exit", "freeze", "resume", "clear", "renew"]

FROZEN: frozenset[Reason] = frozenset({"freeze", "untrusted"})
EXITING: frozenset[Reason] = frozenset({"exit", "loss", "mandate", "overnight"})
MAX_PAUSES = 16


class Party(Record):
    """Who asked. The caller must authenticate this before it reaches here."""

    role: Literal["owner", "agent"]
    name: Identifier


class Hold(Record):
    reason: Reason
    party: Party | None = None

    @model_validator(mode="after")
    def owned(self) -> Self:
        if (self.reason == "pause") != (self.party is not None):
            raise ValueError("Only a requested pause belongs to a party")
        return self


def _order(hold: Hold) -> tuple[str, str, str]:
    party = hold.party
    return hold.reason, party.role if party else "", party.name if party else ""


class Holds(Record):
    """A bounded, sorted set. Equal sets have equal identities in the journal."""

    # No defaults. A damaged record must fail to load, not read as "nothing held".
    schema_version: Literal["paper-holds-2"]
    revision: int = Field(ge=0, strict=True)
    active: tuple[Hold, ...] = Field(max_length=MAX_PAUSES + 11)

    @model_validator(mode="after")
    def canonical(self) -> Self:
        keys = [_order(hold) for hold in self.active]
        if keys != sorted(set(keys)):
            raise ValueError("Holds must be unique and sorted")
        if sum(hold.reason == "pause" for hold in self.active) > MAX_PAUSES:
            raise ValueError("Too many separate pauses")
        return self

    @property
    def reasons(self) -> frozenset[Reason]:
        return frozenset(hold.reason for hold in self.active)

    def add(self, hold: Hold) -> Holds:
        active = {*self.active, hold}
        pauses = {item for item in active if item.reason == "pause"}
        if pauses and ("pauses" in self.reasons or len(pauses) > MAX_PAUSES):
            # Merge them all, so the order of arrival cannot change the result.
            active = (active - pauses) | {Hold(reason="pauses")}
        # A repeat is a new incident. An earlier release must not lift it.
        return _holds(self.revision + 1, active)


def _holds(revision: int, active: Iterable[Hold]) -> Holds:
    return Holds(
        schema_version="paper-holds-2",
        revision=revision,
        active=tuple(sorted(active, key=_order)),
    )


def _lift(holds: Holds, revision: int, *lifted: Hold) -> Holds:
    """Remove holds. The callers check who asks and why.

    A revision is unique only within one journal. The store must also match the
    journal, campaign and request before it calls ``command`` or ``recover``.
    """
    if type(revision) is not int or revision != holds.revision:
        raise _refuse("Something changed. Read the current state and ask again.")
    return _holds(holds.revision + 1, set(holds.active) - set(lifted))


@dataclass(frozen=True, slots=True)
class Facts:
    """Fresh observations for one decision. Pass False or UNKNOWN when not proved."""

    market: Market
    reconciled: bool
    flat: bool
    orders: Orders
    mandate_current: bool
    style: Style = Style.SESSION

    def __post_init__(self) -> None:
        if type(self.market) is not Market or type(self.orders) is not Orders:
            raise TypeError("Name the market and order state explicitly")
        if type(self.style) is not Style:
            raise TypeError("Name the approved style explicitly")
        flags = (self.reconciled, self.flat, self.mandate_current)
        if any(type(flag) is not bool for flag in flags):
            raise TypeError("Control facts must be booleans")

    @property
    def settled(self) -> bool:
        return self.reconciled and self.flat and self.orders is Orders.NONE

    @property
    def orderly(self) -> bool:
        """Safe to leave overnight, or to renew, under the approved style."""
        if self.style is Style.SESSION:
            return self.settled
        return self.reconciled and self.orders is Orders.NONE


@dataclass(frozen=True, slots=True)
class Permissions:
    buy: bool
    sell: bool
    cancel: bool


def starting() -> Holds:
    """Begin a new journal with no approval. A restart adds a fault to saved holds."""
    return _holds(0, (Hold(reason="mandate"), Hold(reason="restart")))


def mode(holds: Holds, facts: Facts) -> Mode:
    if holds.reasons & FROZEN:
        return Mode.FROZEN
    if facts.market is Market.CLOSED and facts.settled:
        return Mode.OFF
    ending = set(holds.reasons & EXITING)
    if not facts.mandate_current:
        ending.add("mandate")
    if facts.style is Style.HELD and "mandate" in ending:
        # The approval ended, so buying stops. The loss limit still applies.
        ending.remove("mandate")
        if not ending:
            return Mode.PAUSED
    if ending:
        return Mode.EXIT_ONLY
    if holds.active or not facts.reconciled or facts.market is not Market.OPEN:
        return Mode.PAUSED
    return Mode.RUNNING


def permissions(holds: Holds, facts: Facts) -> Permissions:
    """Say what the rules allow. The final claim still checks quote, size and slot.

    One order at a time, and in SESSION one position. A sale needs a proved position.
    It does not need a mandate, model or signal. Cancelling an order proved to be ours
    stays available even when frozen, because a cancel cannot create a position.
    """
    current = mode(holds, facts)
    ready = (
        facts.market is Market.OPEN and facts.reconciled and facts.orders is Orders.NONE
    )
    return Permissions(
        buy=current is Mode.RUNNING
        and ready
        and (facts.flat or facts.style is Style.HELD),
        sell=current is not Mode.FROZEN and ready and not facts.flat,
        cancel=facts.orders is Orders.OWN,
    )


def _refuse(detail: str) -> FoundryError:
    return FoundryError("control_refused", detail, 409)


def command(
    holds: Holds,
    facts: Facts,
    party: Party,
    request: Command,
    revision: int | None = None,
) -> Holds:
    """Apply a request. Safer requests always succeed and need no revision.

    A request that loosens a hold checks who is asking, the facts and the revision.
    """
    if request == "pause":
        return holds.add(Hold(reason="pause", party=party))
    if request == "exit":
        return holds.add(Hold(reason="exit"))
    if request == "freeze":
        return holds.add(Hold(reason="freeze"))
    if revision is None:
        raise _refuse("Name the state revision this request was based on.")
    if holds.reasons & FROZEN:
        raise _refuse("Frozen. Check the broker, then start a reviewed journal.")
    if request == "resume":
        own = Hold(reason="pause", party=party)
        lifted = (
            tuple(h for h in holds.active if h.reason in ("pause", "pauses"))
            if party.role == "owner"
            else (own,)
        )
        if not any(hold in holds.active for hold in lifted):
            raise _refuse("No pause here is yours to lift.")
        return _lift(holds, revision, *lifted)
    if request in ("clear", "renew"):
        if party.role != "owner":
            raise _refuse("Only the owner can clear a limit or renew a mandate.")
        ready = facts.orderly if request == "renew" else facts.settled
        if facts.market is not Market.CLOSED or not ready:
            raise _refuse("Do this after a confirmed close, once the account agrees.")
        if request == "renew":
            if not facts.mandate_current:
                raise _refuse("Install a current mandate first.")
            return _lift(holds, revision, Hold(reason="mandate"))
        return _lift(
            holds, revision, *(Hold(reason=r) for r in ("exit", "loss", "overnight"))
        )
    raise _refuse("Unsupported control request.")


def fault(holds: Holds, cause: Fault) -> Holds:
    return holds.add(Hold(reason=cause))


def recover(holds: Holds, facts: Facts, cause: Fault, revision: int) -> Holds:
    """Lift one fault after its own check passes. Leave every other hold in place.

    Take the revision before starting that check. A new incident then voids it.
    """
    if cause not in ("restart", "data", "alerts", "host"):
        raise _refuse("This hold cannot recover without the owner.")
    if cause == "restart" and not facts.reconciled:
        raise _refuse("Reconcile the account before ending a restart pause.")
    return _lift(holds, revision, Hold(reason=cause))


def limit(holds: Holds, cause: Limit) -> Holds:
    """Record a limit. Save ``mandate`` as soon as an approval ends."""
    return holds.add(Hold(reason=cause))


def close(holds: Holds, facts: Facts) -> Holds:
    """End a session. Anything the style does not allow overnight blocks purchases.

    Without proof that the market closed, reconcile again before buying. A HELD
    portfolio that cannot be reconciled is not sold for that reason alone.
    """
    if facts.orderly:
        proved = facts.market is Market.CLOSED
        return holds if proved else fault(holds, "restart")
    if facts.style is Style.HELD:
        return fault(holds, "restart")
    return holds.add(Hold(reason="overnight"))
