"""Owner limits for a bounded run of unattended paper sessions.

A mandate can lower exposure or end. It has no method that raises a limit. A valid
record is necessary, never sufficient, for an order.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Final, Literal, Self

from pydantic import BeforeValidator, Field, model_validator

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.control.state import Style
from signal_foundry.trading.market_time import Session
from signal_foundry.trading.models import (
    Digest,
    Nonnegative,
    Positive,
    Record,
    Symbol,
)

# The owner's ceilings, for paper only: 3% when flat by each close, 15% when held.
MAX_LOSS_PCT: Final = {Style.SESSION: Decimal(3), Style.HELD: Decimal(15)}
MAX_SESSIONS: Final = 5


def _day(value: object) -> date:
    """Accept a plain date or its exact text, so 0 cannot become 1970-01-01."""
    if isinstance(value, str):
        parsed = date.fromisoformat(value)
        # Python also reads week dates such as 2026-W03-1. Accept one spelling.
        value = parsed if parsed.isoformat() == value else None
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("Write each session as YYYY-MM-DD")
    if value.weekday() >= 5:
        raise ValueError("A session cannot fall on a weekend")
    return value


SessionDay = Annotated[date, BeforeValidator(_day)]


class Caps(Record):
    """Limits in force now. Combining two sets keeps the tighter of each value.

    A delayed cut therefore cannot replace a newer, smaller one. An empty symbol
    list or a zero ends purchases. It never blocks selling shares already held.
    """

    maximum_order_notional: Nonnegative
    purchases_per_session: int = Field(ge=0, le=20, strict=True)
    symbols: tuple[Symbol, ...] = Field(max_length=5)

    @model_validator(mode="after")
    def canonical(self) -> Self:
        if self.symbols != tuple(sorted(set(self.symbols))):
            raise ValueError("Symbols must be unique and sorted")
        return self

    def tighten(self, other: Caps) -> Caps:
        smaller = min(self.maximum_order_notional, other.maximum_order_notional)
        return Caps.model_validate(
            {
                # Decimal prints a tiny amount as 1E-8, which the parser refuses.
                "maximum_order_notional": f"{smaller:f}",
                "purchases_per_session": min(
                    self.purchases_per_session, other.purchases_per_session
                ),
                "symbols": tuple(sorted(set(self.symbols) & set(other.symbols))),
            }
        )


class ExitPolicy(Record):
    """Bounds for selling one position. A slot is one sale order, not one request."""

    attempts: int = Field(default=3, ge=1, le=4, strict=True)
    reserved_slots: int = Field(default=3, ge=1, le=4, strict=True)
    request_budget: int = Field(default=32, ge=1, le=64, strict=True)
    concession_bps: int = Field(default=10, ge=0, le=50, strict=True)
    # Start this long before the close.
    lead_seconds: int = Field(default=1200, ge=15, le=3600, strict=True)

    @model_validator(mode="after")
    def enough(self) -> Self:
        if self.reserved_slots < self.attempts:
            raise ValueError("Reserve a slot for every exit attempt")
        if self.request_budget < 5 * self.attempts + 3:
            raise ValueError("Too few requests to finish every exit attempt")
        return self


class Mandate(Record):
    """Freeze who, what, how much and when.

    ``start_equity`` belongs to the campaign. Carry it, with the highest equity, into
    each renewal. Resetting it would allow a new maximum loss every week.
    """

    schema_version: Literal["paper-mandate-3"] = "paper-mandate-3"
    environment: Literal["alpaca-paper"] = "alpaca-paper"
    style: Style = Style.SESSION
    account: Digest
    campaign: Digest
    configurations: tuple[Digest, ...] = Field(min_length=1, max_length=8)
    symbols: tuple[Symbol, ...] = Field(min_length=1, max_length=5)
    sessions: tuple[SessionDay, ...] = Field(min_length=1, max_length=MAX_SESSIONS)
    start_equity: Positive
    maximum_order_notional: Positive = Decimal(100)
    # Checked at entry only. A position that has grown past it can still be sold.
    maximum_position_notional: Positive = Decimal(100)
    purchases_per_session: int = Field(default=2, ge=1, le=20, strict=True)
    # Triggers, not guarantees. A sale can fill below the last price. HELD does not
    # widen these defaults: the owner's record must state its own numbers.
    daily_loss_pct: Positive = Decimal(1)
    total_loss_pct: Positive = Decimal("2.5")
    exit_policy: ExitPolicy = ExitPolicy()
    last_resort_market_exit: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def bounded(self) -> Self:
        for values in (self.configurations, self.symbols, self.sessions):
            if len(set(values)) != len(values):
                raise ValueError("Mandate entries must be unique")
        if self.sessions != tuple(sorted(self.sessions)):
            raise ValueError("List sessions in date order")
        if (self.sessions[-1] - self.sessions[0]).days > 10:
            raise ValueError("Approve one short run of sessions at a time")
        if not self.daily_loss_pct <= self.total_loss_pct <= MAX_LOSS_PCT[self.style]:
            raise ValueError("Loss triggers exceed the owner's ceiling")
        if not (
            self.maximum_order_notional
            <= self.maximum_position_notional
            <= self.start_equity
        ):
            raise ValueError("Keep order <= position <= starting equity")
        return self

    @property
    def caps(self) -> Caps:
        return Caps(
            maximum_order_notional=self.maximum_order_notional,
            purchases_per_session=self.purchases_per_session,
            symbols=tuple(sorted(self.symbols)),
        )

    def admit(self, calendar: Sequence[Session]) -> None:
        """Refuse a date the exchange calendar does not list, such as a holiday."""
        listed = {session.day for session in calendar}
        if any(day.isoformat() not in listed for day in self.sessions):
            raise FoundryError(
                "mandate_calendar", "Approve only listed exchange sessions."
            )

    def current(self, session: date) -> bool:
        """Permit purchases only on a listed exchange date. Exits never ask."""
        return session in self.sessions

    def loss_reached(
        self, *, equity: Decimal, day_start: Decimal, high_water: Decimal
    ) -> bool:
        """Compare sampled equity with today's first value and the campaign's best.

        The daily trigger uses the day's start, not its peak. The total trigger uses
        the highest equity, which the caller must update in the same write as equity.

        Percentages apply to starting equity, so gains never widen the allowance.
        This detects a loss after it happens. It cannot cap one.
        """
        values = (equity, day_start, high_water)
        if any(not value.is_finite() or value < 0 for value in values):
            raise FoundryError("loss_inputs", "Equity must be finite and nonnegative.")
        if high_water < max(self.start_equity, day_start, equity):
            raise FoundryError(
                "loss_inputs", "Highest equity cannot be below an earlier value."
            )
        unit = self.start_equity / 100
        return (
            day_start - equity >= self.daily_loss_pct * unit
            or high_water - equity >= self.total_loss_pct * unit
        )
