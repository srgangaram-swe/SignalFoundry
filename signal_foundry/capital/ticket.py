"""A single share, a named account, a bounded lifetime and exact consent.

The synthetic mandate has no value outside its drill. This module cannot issue
a live mandate, read credentials, or contact a broker. All arithmetic is USD.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sys
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.models import (
    Account,
    Clock,
    Digest,
    Instant,
    Intent,
    Positive,
    Quote,
    Record,
    Side,
    Symbol,
    timestamp,
)

Environment = Literal["drill", "alpaca-live"]
CHECKLIST = "e6eedb99ae73e9f775d51997636be9799a34b25dfa9ebd33423cc13527f66b3c"
CENTS = Decimal("0.01")
FEE_RESERVE = Decimal("0.25")
ONE = Decimal(1)
ZERO = Decimal(0)


def require(condition: bool, code: str, message: str) -> None:
    """Expose only fixed operator messages. Never echo the input or broker body."""
    if not condition:
        raise FoundryError(code, message, 409)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


class Mandate(Record):
    """Limits frozen by a future owner decision or a fictitious drill.

    A valid shape is necessary but never sufficient for network dispatch.
    """

    environment: Environment
    account: Digest
    checklist: Digest
    campaign: Digest
    strategy: Digest
    review: Digest
    approval: Digest
    symbol: Symbol
    cap: Positive
    allowed_from: Instant
    expires: Instant
    start_equity: Positive
    high_water: Positive

    @model_validator(mode="after")
    def limits(self) -> Self:
        identities = (
            self.account,
            self.review,
            self.campaign,
            self.approval,
            self.strategy,
        )
        if (
            self.checklist != CHECKLIST
            or "0" * 64 in identities
            or len(set(identities)) != 5
        ):
            raise ValueError("Missing or conflicting mandate bindings")
        if (
            not self.allowed_from
            < self.expires
            <= self.allowed_from + timedelta(hours=8)
        ):
            raise ValueError("Require one bounded approval window")
        if not self.cap <= 1000 or self.cap.as_tuple().exponent not in {0, -1, -2}:
            raise ValueError("Invalid deployment cap")
        if self.start_equity < self.cap or self.high_water < self.start_equity:
            raise ValueError("Invalid equity anchors")
        if (self.symbol == "DEMO") != (self.environment == "drill"):
            raise ValueError("Drill symbols cannot cross environments")
        return self

    def current(self, now: datetime) -> None:
        require(
            self.allowed_from <= timestamp(now) < self.expires,
            "capital_expired",
            "The approval window is closed.",
        )


class Observation(Record):
    environment: Environment
    symbol: Symbol
    account: Account
    clock: Clock
    quote: Quote
    tradable: bool = Field(strict=True)
    open_orders: int = Field(ge=0, le=101, strict=True)


class Ticket(Record):
    environment: Environment
    mandate: Digest
    intent: Intent
    issued: Instant
    expires: Instant
    snapshot: Digest

    @model_validator(mode="after")
    def fixed(self) -> Self:
        if not self.issued < self.expires <= self.issued + timedelta(seconds=45):
            raise ValueError("Invalid confirmation lifetime")
        if self.intent.quantity != ONE or not is_price(self.intent.limit_price):
            raise ValueError("Invalid quantity or limit price")
        prefix = "sfd-" if self.environment == "drill" else "sfl-"
        if not self.intent.client_order_id.startswith(prefix):
            raise ValueError("Order namespace mismatch")
        return self

    def phrase(self) -> str:
        i = self.intent
        return (
            f"{self.environment.upper()} {i.side.upper()} 1 {i.symbol} "
            f"{i.limit_price:.2f} {self.identity[:8].upper()}"
        )

    def current(self, mandate: Mandate, now: datetime) -> None:
        mandate.current(now)
        require(
            self.mandate == mandate.identity
            and self.environment == mandate.environment
            and self.intent.symbol == mandate.symbol
            and self.expires <= mandate.expires,
            "capital_binding",
            "Order and authorization do not match.",
        )
        require(
            self.issued <= now < self.expires,
            "ticket_expired",
            "This ticket has expired.",
        )


def is_price(price: Decimal) -> bool:
    return ONE <= price <= 100 and price == price.quantize(CENTS)


def _account(m: Mandate, s: Observation, side: Side, price: Decimal) -> None:
    a = s.account
    require(
        s.environment == m.environment
        and s.symbol == m.symbol
        and a.digest == m.account,
        "capital_binding",
        "Account, market or symbol differs from approval.",
    )
    require(
        s.tradable and not a.blocked and s.open_orders == 0,
        "capital_restricted",
        "Resolve working orders or account restrictions.",
    )
    if side == "buy":
        require(
            not a.positions and min(a.cash, a.buying_power) >= price + FEE_RESERVE,
            "capital_funds",
            "A new entry needs a flat account and sufficient cash.",
        )
    else:
        require(
            len(a.positions) == 1
            and a.positions[0].symbol == m.symbol
            and a.positions[0].quantity == ONE,
            "capital_position",
            "Sell only a single reconciled, owned share.",
        )
    require(
        a.cash >= 0
        and price + FEE_RESERVE <= m.cap / 4
        and (not a.positions or a.positions[0].market_value <= m.cap / 4),
        "capital_limit",
        "Position or cash limit exceeded.",
    )
    require(
        m.start_equity - a.equity < min(Decimal(25), m.cap / 10)
        and m.high_water - a.equity < m.cap / 5,
        "capital_loss",
        "Daily loss or drawdown threshold reached.",
    )


def _market(s: Observation, now: datetime) -> None:
    q = s.quote
    require(
        s.clock.is_open
        and s.clock.next_close > now + timedelta(minutes=10)
        and s.clock.next_close <= now + timedelta(hours=7)
        and s.clock.next_open > s.clock.next_close,
        "capital_market",
        "Require regular hours with ten minutes left.",
    )
    for observed, seconds in ((s.account.observed_at, 10), (s.clock.at, 5), (q.at, 5)):
        require(
            timedelta(0) <= now - observed < timedelta(seconds=seconds),
            "capital_stale",
            "Account, clock or quote is stale or future-dated.",
        )
    require(
        0 < q.bid < q.ask
        and min(q.ask_size, q.bid_size) >= ONE
        and (q.ask - q.bid) * 10000 <= q.bid * 25,
        "capital_spread",
        "The quote is locked, too wide or too small.",
    )


def admission(
    m: Mandate, s: Observation, side: Side, price: Decimal, now: datetime
) -> None:
    """O(1) after bounded record decoding. No margin, borrowing or price chasing."""
    m.current(now)
    _market(s, now)
    require(
        side in {"buy", "sell"} and is_price(price),
        "capital_price",
        "Only one whole share at a cent limit from $1 to $100.",
    )
    require(
        s.quote.bid <= price <= s.quote.ask,
        "capital_moved",
        "The displayed limit is outside the latest spread.",
    )
    _account(m, s, side, price)


def prepare(m: Mandate, s: Observation, side: Side, now: datetime) -> Ticket:
    price = s.quote.ask if side == "buy" else s.quote.bid
    admission(m, s, side, price, now)
    prefix = "sfd-" if m.environment == "drill" else "sfl-"
    intent = Intent(
        client_order_id=prefix + secrets.token_hex(16),
        symbol=m.symbol,
        side=side,
        quantity=ONE,
        limit_price=price.quantize(CENTS),
    )
    return Ticket(
        environment=m.environment,
        mandate=m.identity,
        intent=intent,
        issued=now,
        expires=min(m.expires, now + timedelta(seconds=45)),
        snapshot=s.identity,
    )


def consent(ticket: Ticket) -> str:
    """Local terminal only. Do not accept a flag, stdin pipe or browser response."""
    require(
        sys.stdin.isatty() and sys.stderr.isatty(),
        "terminal_required",
        "Confirm the exact order in an interactive Terminal.",
    )
    label = "SIMULATION ONLY" if ticket.environment == "drill" else "LIVE MONEY"
    print(f"\n{label}   |   DAY limit   |   Regular hours only", file=sys.stderr)
    print(
        f"Mandate {ticket.mandate[:12]}   |   Expires {ticket.expires.isoformat()}",
        file=sys.stderr,
    )
    print(
        "Type the exact line below to confirm this one order. Enter cancels.",
        file=sys.stderr,
    )
    print(ticket.phrase(), file=sys.stderr, flush=True)
    try:
        answer = sys.stdin.readline(128)
    except (EOFError, OSError) as exc:
        raise FoundryError(
            "confirmation_refused", "Cannot read terminal consent."
        ) from exc
    require(
        answer.isascii() and hmac.compare_digest(answer, ticket.phrase() + "\n"),
        "confirmation_refused",
        "No matching confirmation. No order sent.",
    )
    return ticket.identity
