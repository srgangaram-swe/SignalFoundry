"""Decide whether this computer can be trusted to buy unattended.

The caller reads the hardware about once a minute. These rules read nothing. They
detect sleep after it happens and cannot prevent it. A bad reading stops purchases.
It never sells, because shares may be held for days.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

from signal_foundry.trading.control.state import (
    FROZEN,
    Facts,
    Hold,
    Holds,
    fault,
    recover,
)

MAX_CLOCK_ERROR: Final = timedelta(seconds=2)
MAX_AGE: Final = timedelta(seconds=30)
MAX_GAP: Final = timedelta(seconds=150)  # Two missed checks and some slack.


def _elapsed(start: datetime, end: datetime) -> timedelta:
    """Real time passed. Two local times in one zone ignore a daylight saving change."""
    if start.utcoffset() is None or end.utcoffset() is None:
        raise ValueError("Host times need an explicit timezone")
    return end.astimezone(UTC) - start.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Reading:
    """One check. Pass False or None for anything that could not be measured."""

    at: datetime
    mains_power: bool
    sleep_blocked: bool
    online: bool
    clock_error: timedelta | None

    def __post_init__(self) -> None:
        flags = (self.mains_power, self.sleep_blocked, self.online)
        if any(type(flag) is not bool for flag in flags):
            raise TypeError("Host flags must be booleans")
        if self.at.utcoffset() is None:
            raise ValueError("Host readings need an explicit timezone")


@dataclass(frozen=True, slots=True)
class Watch:
    """Carry between checks, and save it so a restart cannot hide a gap."""

    last: datetime | None = None


@dataclass(frozen=True, slots=True)
class Verdict:
    at: datetime
    revision: int  # Holds revision read before the check began.
    ready: bool
    interrupted: bool  # Slept, stalled or the clock moved. Reconcile before buying.
    on_battery: bool


def assess(watch: Watch, reading: Reading, revision: int) -> tuple[Watch, Verdict]:
    """Judge one reading. Take ``revision`` before reading the hardware."""
    gap = _elapsed(watch.last, reading.at) if watch.last else timedelta()
    interrupted = not timedelta() <= gap <= MAX_GAP
    clock = reading.clock_error
    verdict = Verdict(
        at=reading.at,
        revision=revision,
        ready=(
            reading.mains_power
            and reading.sleep_blocked
            and reading.online
            and clock is not None
            and abs(clock) <= MAX_CLOCK_ERROR
            and not interrupted
        ),
        interrupted=interrupted,
        on_battery=not reading.mains_power,
    )
    return Watch(last=reading.at), verdict


def apply(holds: Holds, facts: Facts, verdict: Verdict, now: datetime) -> Holds:
    """Turn a verdict into holds. A good reading lifts only the host fault.

    Every bad verdict is a new incident, even if one is already held. That voids any
    good reading taken before it. A repeated delivery only costs one more check. An
    old verdict, or one from before a newer hold, lifts nothing.
    """
    if not verdict.ready:
        holds = fault(holds, "host")
        return fault(holds, "restart") if verdict.interrupted else holds
    current = (
        verdict.revision == holds.revision
        and timedelta() <= _elapsed(verdict.at, now) <= MAX_AGE
    )
    held = Hold(reason="host") in holds.active and not holds.reasons & FROZEN
    if current and held:
        return recover(holds, facts, "host", verdict.revision)
    return holds
