"""Offline manual rehearsal with distinct client and broker persistence.

A simulated disconnect occurs after the simulated broker commits and before
the caller sees a response. Reopening both databases must recover by lookup.
There is no transport selection, Keychain access or network in this module.
"""

from __future__ import annotations

import secrets
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from signal_foundry.boundary import FoundryError
from signal_foundry.capital.desk import Book, now, place, reconcile
from signal_foundry.capital.ticket import (
    CHECKLIST,
    Mandate,
    Observation,
    Ticket,
    digest,
    require,
)
from signal_foundry.trading.models import Account, Clock, Order, Position, Quote
from signal_foundry.trading.store import Journal

Scenario = Literal["filled", "lost-ack", "partial", "rejected", "outage"]
SCENARIOS = ("filled", "lost-ack", "partial", "rejected", "outage")


def synthetic() -> Mandate:
    start = now()
    return Mandate(
        environment="drill",
        symbol="DEMO",
        account=digest(secrets.token_hex(16)),
        checklist=CHECKLIST,
        campaign=digest("fictional campaign"),
        strategy=digest("fictional signal"),
        review=digest("unqualified"),
        approval=digest("no monetary value"),
        cap=Decimal("200.00"),
        allowed_from=start,
        expires=start + timedelta(minutes=15),
        start_equity=Decimal("200.00"),
        high_water=Decimal("200.00"),
    )


class SimulatedVenue(Journal):
    database_name = "venue.sqlite"


class Drill:
    """A deterministic two-price stock with no mapping to a real symbol."""

    def __init__(self, venue: SimulatedVenue, mandate: Mandate, scenario: str) -> None:
        require(
            mandate.environment == "drill" and scenario in SCENARIOS,
            "drill_only",
            "Select a supported offline scenario.",
        )
        self.venue = venue
        self.m = mandate
        self.scenario = scenario
        binding = {"id": mandate.identity, "scenario": scenario}
        with venue.transaction():
            if venue.get("binding") is None:
                require(
                    venue.event_count() == 0,
                    "drill_mismatch",
                    "Unbound rehearsal store.",
                )
                venue._set("binding", binding)
                venue._append("venue_open", binding)
            require(
                venue.get("binding") == binding,
                "drill_mismatch",
                "Incorrect rehearsal store.",
            )

    def snapshot(self) -> Observation:
        at = now()
        quantity = Decimal(0)
        cash = self.m.start_equity
        pending = 0
        for side in ("buy", "sell"):
            raw = self.venue.get(side)
            if raw is not None:
                o = Order.model_validate(raw)
                movement = o.filled_quantity if side == "buy" else -o.filled_quantity
                quantity += movement
                cash -= movement * (o.average_price or Decimal(0))
                pending += int(o.state == "partially_filled")
        price = Decimal("24.99")
        positions = (
            (Position(symbol="DEMO", quantity=quantity, market_value=quantity * price),)
            if quantity
            else ()
        )
        account = Account(
            digest=self.m.account,
            cash=cash,
            equity=cash + quantity * price,
            buying_power=cash,
            blocked=False,
            positions=positions,
            observed_at=at,
        )
        return Observation(
            environment="drill",
            symbol="DEMO",
            account=account,
            clock=Clock(
                at=at,
                is_open=True,
                next_open=at + timedelta(days=1),
                next_close=at + timedelta(hours=1),
            ),
            quote=Quote(
                at=at,
                bid=price,
                ask=Decimal("25.00"),
                bid_size=Decimal(100),
                ask_size=Decimal(100),
            ),
            tradable=True,
            open_orders=pending,
        )

    def submit(self, ticket: Ticket, claim: Callable[[], None]) -> Order:
        ticket.current(self.m, now())
        require(ticket.environment == "drill", "drill_only", "Synthetic venue only.")
        claim()
        if self.scenario == "outage":
            raise FoundryError(
                "drill_outage", "Simulated outage. Lookup required. Do not retry.", 503
            )
        qty = {"partial": "0.5", "rejected": "0"}.get(self.scenario, "1")
        result = Order(
            broker_id=str(uuid.uuid4()),
            intent=ticket.intent,
            state=(
                "partially_filled"
                if qty == "0.5"
                else "rejected" if qty == "0" else "filled"
            ),
            filled_quantity=Decimal(qty),
            average_price=None if qty == "0" else ticket.intent.limit_price,
        )
        with self.venue.transaction():
            require(
                self.venue.get(ticket.intent.side) is None,
                "drill_repeat",
                "Order slot consumed.",
            )
            self.venue._set(ticket.intent.side, result.wire())
            self.venue._append("venue_received", result.wire())
        if self.scenario == "lost-ack":
            raise FoundryError(
                "drill_uncertain",
                "Simulated disconnect after dispatch. Reconcile before anything else.",
                409,
            )
        return result

    def lookup(self, ticket: Ticket) -> Order | None:
        saved = self.venue.get(ticket.intent.side)
        return Order.model_validate(saved) if saved else None


def exercise(
    state: Path, operation: str, scenario: str | None = None
) -> dict[str, object]:
    """One explicit operation. A second entry in the same store is impossible."""
    path = state / "manual-drill"
    if operation != "begin":
        require(
            (path / Book.database_name).is_file(),
            "drill_missing",
            "Begin a drill first.",
        )
    with closing(Book(path)) as book:
        if operation == "begin":
            with book.exclusive():
                require(
                    book.get("mandate") is None and scenario in SCENARIOS,
                    "drill_used",
                    "Choose an unused private state and a valid scenario.",
                )
                book.open(synthetic())
                book.set("scenario", scenario, kind="drill_scenario")
        if operation == "stop":
            book.stop()
        elif operation == "audit":
            return {
                "environment": "drill",
                "live_authorized": False,
                **book.audit(limit=256),
            }
        elif operation in {"confirm", "reconcile"}:
            m = Mandate.model_validate(book.get("mandate"))
            with closing(SimulatedVenue(path)) as venue:
                broker = Drill(venue, m, book.get("scenario"))
                if operation == "confirm":
                    place(book, m, broker)
                else:
                    reconcile(book, m, broker)
        elif operation not in {"status", "begin"}:
            raise FoundryError("drill_operation", "Unknown rehearsal operation.")
        return {**book.status(), "scenario": book.get("scenario")}
