"""Verify one-share trips against cost, cash, chronology and risk constraints."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from signal_foundry.trading.models import Record, Symbol
from signal_foundry.trading.pace.schedule import (
    COARSE,
    COUNT,
    DIPS,
    FIRST,
    MAX_TRIPS,
    RANK,
    STRIDE,
    Account,
    Rule,
)
from signal_foundry.trading.policy_lab.opening_contract import (
    COST,
    LOSS,
    PRICE_LIMIT,
    Finite,
    Price,
)
from signal_foundry.trading.policy_lab.plan import CAPITAL, ENTRY_CAP, HURDLE

Status = Literal["closed", "gap", "entry_limit", "exit_limit", "loss_limit"]
ZERO = Decimal(0)


class Signal(Record):
    """Decision before the next open. Only a completed signal can enter a ticket."""

    symbol: Symbol
    minute: StrictInt = Field(ge=FIRST, lt=FIRST + COUNT)
    hold: Literal[5, 15]
    close: Price = Field(le=ENTRY_CAP)
    dip: Finite
    bounce: bool = Field(strict=True)
    prediction: Finite | None

    @property
    def sale(self) -> int:
        return self.minute + 1 + self.hold

    def validate_rule(self, rule: Rule) -> None:
        if rule == "cash" or (rule in COARSE and (self.minute - FIRST) % STRIDE):
            raise ValueError("Unexpected trading minute")
        if (self.bounce and self.dip >= -HURDLE) or (
            rule in ("bounce", "screened") and not self.bounce
        ):
            raise ValueError("Invalid reversal signal")
        if rule in DIPS:
            if self.prediction is not None or self.hold != 5 or self.dip >= 0:
                raise ValueError("Expected a five-minute dip")
        elif self.prediction is None or (
            rule not in RANK and self.prediction <= HURDLE
        ):
            raise ValueError("Insufficient forecast")


class Ticket(Record):
    """Failures preserve the prices observed through the first interruption."""

    signal: Signal
    buy: Price | None
    sell: Price | None
    low: Price | None
    status: Status
    net: Finite | None


class SessionBook(Record):
    orders: tuple[Ticket, ...] = Field(max_length=MAX_TRIPS)
    rejected: StrictInt = Field(ge=0, le=COUNT)
    net: Finite | None


def debit(price: float) -> Decimal:
    return Decimal(str(price)) * (1 + COST)


def price_trip(
    prior: Decimal,
    buy: float | None,
    sell: float | None = None,
    low: float | None = None,
) -> tuple[Status, Decimal | None]:
    """Return net only on a closed trip, with carry from the same five-day book."""
    if buy is None or buy > PRICE_LIMIT or sell is None:
        if sell is not None or low is not None:
            raise ValueError("Unexpected partial price path")
        return ("entry_limit" if buy is not None and buy > PRICE_LIMIT else "gap"), None
    if low is None or low > min(buy, sell):
        raise ValueError("Invalid intratrade low")
    if sell > PRICE_LIMIT:
        return "exit_limit", None
    paid = debit(buy)
    net = Decimal(str(sell)) * (1 - COST) - paid
    if min(ZERO, prior) + min(net, Decimal(str(low)) - paid) <= -LOSS:
        return "loss_limit", None
    return "closed", net


@dataclass
class Cash:
    """Only overnight settlement restores a settled book's sale proceeds."""

    account: Account
    prior: Decimal = ZERO
    available: Decimal = Decimal(CAPITAL)
    trips: int = 0
    failed: bool = False
    sold: int = -1
    opening_pnl: Decimal = ZERO

    @property
    def loss_base(self) -> Decimal:
        """A prior day's gain cannot cover today's losses or expand the cap."""
        return min(self.prior, self.prior - self.opening_pnl)

    def start(self) -> None:
        self.opening_pnl = self.prior
        self.available = Decimal(CAPITAL) + self.prior
        self.sold = -1

    def post(self, ticket: Ticket) -> None:
        if self.failed or self.trips >= MAX_TRIPS or ticket.signal.minute <= self.sold:
            raise ValueError("Overlapping or excess trade")
        if (
            ticket.buy is not None
            and debit(ticket.buy) > self.available
            and ticket.buy <= PRICE_LIMIT
        ):
            raise ValueError("Purchase uses unavailable funds")
        status, net = price_trip(self.loss_base, ticket.buy, ticket.sell, ticket.low)
        if ticket.status != status or ticket.net != (
            None if net is None else float(net)
        ):
            raise ValueError("Ticket and cash flow disagree")
        if net is None or ticket.buy is None:
            self.failed = True
            return
        self.trips += 1
        self.prior += net
        self.available += net if self.account == "immediate" else -debit(ticket.buy)
        self.sold = ticket.signal.sale


class Strategy(Record):
    rule: Rule
    account: Account
    sessions: tuple[SessionBook, ...] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        cash = Cash(self.account)
        for day in self.sessions:
            start = cash.prior
            cash.start()
            for ticket in day.orders:
                ticket.signal.validate_rule(self.rule)
                cash.post(ticket)
            if self.rule in COARSE:
                slots = len(range(0, COUNT, STRIDE))
            else:
                # No decision at or before the planned sale can be rejected
                # for lack of cash when this strategy is already invested.
                slots = COUNT - sum(
                    min(t.signal.sale, FIRST + COUNT - 1) - t.signal.minute
                    for t in day.orders
                )
            if (
                day.rejected + len(day.orders) > slots
                or day.rejected
                and (
                    self.account == "immediate"
                    or self.rule == "cash"
                    or cash.available >= debit(float(PRICE_LIMIT))
                )
            ):
                raise ValueError("Inconsistent cash rejections")
            expected = None if cash.failed else float(cash.prior - start)
            if day.net != expected:
                raise ValueError("Daily balance disagrees")
        return self
