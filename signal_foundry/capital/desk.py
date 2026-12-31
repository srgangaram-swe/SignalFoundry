"""Durable manual order lifecycle. One account, one entry, one optional exit.

Only the local terminal can confirm. A transport calls the admission callback
after connection establishment and before bytes leave the process. Any error
after claiming leaves an unresolved intent. A lookup never dispatches again.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Protocol

from signal_foundry.boundary import FoundryError, decode
from signal_foundry.capital.ticket import (
    Mandate,
    Observation,
    Ticket,
    admission,
    consent,
    prepare,
    require,
)
from signal_foundry.trading.models import Account, Order, Record, Side
from signal_foundry.trading.store import Journal


def now() -> datetime:
    return datetime.now(UTC)


class Broker(Protocol):
    def snapshot(self) -> Observation: ...
    def submit(self, ticket: Ticket, claim: Callable[[], None]) -> Order: ...
    def lookup(self, ticket: Ticket) -> Order | None: ...


class Execution(Record):
    """The first receipt is provisional until independent lookup and accounting."""

    ticket: Ticket
    before: Account
    receipt: Order | None = None
    reconciled: bool = False


class Book(Journal):
    """Use the shared transaction and audit machinery with a separate database."""

    database_name = "manual.sqlite"

    def check_projection(self) -> None:
        """Check materialized order slots against the verified append-only log.

        SQLite makes a normal crash atomic. A missing state row must not
        silently reopen a spent order slot, even after a manual repair.
        """
        expected: dict[str, object] = {}
        dispatched: dict[str, str] = {}
        for kind, payload in self.connection.execute(
            "SELECT kind,payload FROM events ORDER BY seq"
        ):
            if kind == "manual_open":
                expected["mandate"] = decode(payload)
            elif kind == "stop":
                expected["stopped"] = True
            elif kind == "drill_scenario":
                expected["scenario"] = decode(payload)["value"]
            elif kind in {"manual_dispatch", "manual_ack", "manual_settled"}:
                item = Execution.model_validate(decode(payload))
                side = item.ticket.intent.side
                if kind == "manual_dispatch":
                    require(
                        side not in expected, "manual_corrupt", "Repeated order slot."
                    )
                    dispatched[item.ticket.identity] = side
                require(
                    dispatched.get(item.ticket.identity) == side,
                    "manual_corrupt",
                    "Order lacks a matching dispatch.",
                )
                expected[side] = item.wire()
            elif kind == "manual_transmission":
                token = decode(payload)["ticket"]
                require(
                    token in dispatched, "manual_corrupt", "Unclaimed transmission."
                )
                expected["transmitted/" + dispatched[token]] = token
        for key in (
            "mandate",
            "scenario",
            "stopped",
            "buy",
            "sell",
            "transmitted/buy",
            "transmitted/sell",
        ):
            require(
                self.get(key) == expected.get(key),
                "manual_corrupt",
                "State differs from the order log. Inspect the account directly.",
            )

    def open(self, mandate: Mandate) -> None:
        with self.transaction():
            self.check_projection()
            prior = self.get("mandate")
            if prior is None:
                require(
                    self.event_count() == 0,
                    "manual_unbound",
                    "Use a fresh order journal.",
                )
                self._append("manual_open", mandate.wire())
                self._set("mandate", mandate.wire())
            else:
                require(
                    prior == mandate.wire(),
                    "capital_binding",
                    "The journal has another mandate.",
                )

    def entry(self, side: Side) -> Execution | None:
        row = self.get(side)
        if row is None:
            return None
        execution = Execution.model_validate(row)
        require(
            execution.ticket.intent.side == side
            and execution.ticket.mandate
            == Mandate.model_validate(self.get("mandate")).identity,
            "capital_binding",
            "The journal differs from its ticket.",
        )
        return execution

    def next_side(self) -> Side:
        require(
            not self.get("stopped"),
            "manual_stop",
            "Stopped. Check the account directly.",
        )
        buy = self.entry("buy")
        if buy is None:
            return "buy"
        require(
            buy.reconciled
            and buy.receipt is not None
            and buy.receipt.state == "filled",
            "manual_break",
            "No further order until the entry is fully reconciled.",
        )
        require(
            self.entry("sell") is None,
            "manual_complete",
            "This exit slot is already used.",
        )
        return "sell"

    def verify_cash(self, s: Observation, side: Side) -> None:
        if side == "sell":
            buy = self.entry("buy")
            require(
                buy is not None
                and buy.receipt is not None
                and settled(buy, buy.receipt, s.account),
                "manual_break",
                "Cash or position changed since entry reconciliation.",
            )

    def claim(self, m: Mandate, t: Ticket, s: Observation, confirmed: str) -> None:
        """Consume a submission slot before I/O. A stop races only bytes in flight."""
        with self.transaction():
            self.check_projection()
            require(
                self.get("mandate") == m.wire()
                and self.next_side() == t.intent.side
                and confirmed == t.identity,
                "manual_conflict",
                "Approval or order slot changed.",
            )
            self.verify_cash(s, t.intent.side)
            recheck(m, t, s)
            record = Execution(ticket=t, before=s.account)
            self._append("manual_dispatch", record.wire())
            self._set(t.intent.side, record.wire())
        recheck(m, t, s)
        require(not self.get("stopped"), "manual_stop", "Stopped before transmission.")

    def seal(self, ticket: Ticket) -> None:
        """Require the exact claimed intent and expend one TLS transmission slot."""
        with self.transaction():
            self.check_projection()
            pending = self.entry(ticket.intent.side)
            key = "transmitted/" + ticket.intent.side
            require(
                not self.get("stopped")
                and pending is not None
                and pending.ticket == ticket
                and pending.receipt is None
                and self.get(key) is None,
                "manual_conflict",
                "This ticket cannot be dispatched again.",
            )
            self._set(key, ticket.identity)
            self._append("manual_transmission", {"ticket": ticket.identity})

    def observe(
        self, t: Ticket, result: Order, *, account: Account | None = None
    ) -> None:
        """Retain monotone cumulative fills. Never turn an unknown into a retry."""
        with self.transaction():
            self.check_projection()
            prior = self.entry(t.intent.side)
            if prior is None or prior.ticket != t or result.intent != t.intent:
                raise FoundryError(
                    "manual_break", "Broker and local order differ.", 409
                )
            known = prior.receipt
            if known is not None:
                require(
                    progress(known, result), "manual_break", "Order or fills regressed."
                )
            if account is not None:
                require(
                    account.digest == prior.before.digest
                    and not account.blocked
                    and settled(prior, result, account),
                    "manual_break",
                    "Resolve open orders, fills, fees or position differences.",
                )
            if prior.reconciled:
                return
            new = Execution(
                ticket=t,
                before=prior.before,
                receipt=result,
                reconciled=account is not None,
            )
            self._append("manual_settled" if account else "manual_ack", new.wire())
            self._set(t.intent.side, new.wire())

    def status(self) -> dict[str, object]:
        with self.transaction():
            self.check_projection()
            return self._summary()

    def _summary(self) -> dict[str, object]:
        history = []
        quantity = Decimal(0)
        realized = Decimal(0)
        basis = Decimal(0)
        certain = True
        for side in ("buy", "sell"):
            entry = self.entry(side)
            if entry:
                r = entry.receipt
                if not r or not entry.reconciled:
                    certain = False
                elif r.filled_quantity and r.average_price is not None:
                    if side == "buy":
                        quantity = r.filled_quantity
                        basis = r.average_price
                    else:
                        quantity -= r.filled_quantity
                        realized += r.filled_quantity * (r.average_price - basis)
                history.append(
                    {
                        "side": side,
                        "state": r.state if r else "unknown",
                        "filled": str(r.filled_quantity) if r else None,
                        "average": (
                            str(r.average_price) if r and r.average_price else None
                        ),
                        "reconciled": entry.reconciled,
                    }
                )
        return {
            "environment": Mandate.model_validate(self.get("mandate")).environment,
            "stopped": bool(self.get("stopped")),
            "orders": history,
            "reconciled_shares": str(quantity) if certain else None,
            "realized_usd": str(realized) if certain else None,
            "events": self.event_count(),
            "live_authorized": False,
        }


def progress(old: Order, new: Order) -> bool:
    """A terminal outcome or a fill at a fixed cumulative size cannot change."""
    if (
        old.intent != new.intent
        or old.broker_id != new.broker_id
        or old.filled_quantity > new.filled_quantity
    ):
        return False
    if old.state in {"canceled", "expired", "rejected", "filled", "replaced"}:
        return old == new
    return (
        old.filled_quantity != new.filled_quantity
        or old.average_price == new.average_price
    )


def settled(entry: Execution, order: Order, account: Account) -> bool:
    """Exact USD reconciliation. Unsupported fees or corrections need investigation."""
    if order.state not in {"filled", "rejected", "canceled", "expired"}:
        return False
    if order.state == "rejected" and order.filled_quantity:
        return False
    buying = order.intent.side == "buy"
    filled = order.filled_quantity
    cost = filled * (order.average_price or Decimal(0))
    expected = entry.before.cash + (-cost if buying else cost)
    quantity = filled if buying else order.intent.quantity - filled
    positions = account.positions
    matches = (
        not positions
        if not quantity
        else len(positions) == 1
        and positions[0].symbol == order.intent.symbol
        and positions[0].quantity == quantity
    )
    return expected == account.cash and matches


def recheck(m: Mandate, t: Ticket, s: Observation) -> None:
    instant = now()
    t.current(m, instant)
    admission(m, s, t.intent.side, t.intent.limit_price, instant)


def place(book: Book, m: Mandate, broker: Broker) -> Ticket:
    """Run under an exclusive operator lock. Never confirm an exit implicitly."""
    with book.exclusive():
        book.open(m)
        side = book.next_side()
        first = broker.snapshot()
        book.verify_cash(first, side)
        ticket = prepare(m, first, side, now())
        book.append("manual_preview", ticket.wire())
        confirmed = consent(ticket)
        ticket.current(m, now())
        require(not book.get("stopped"), "manual_stop", "Stopped while confirming.")
        latest = broker.snapshot()
        require(
            latest.account.cash == first.account.cash
            and [(p.symbol, p.quantity) for p in latest.account.positions]
            == [(p.symbol, p.quantity) for p in first.account.positions],
            "manual_break",
            "Cash or holdings changed during confirmation.",
        )
        recheck(m, ticket, latest)
        receipt = broker.submit(
            ticket, lambda: book.claim(m, ticket, latest, confirmed)
        )
        book.observe(ticket, receipt)
        return ticket


def reconcile(book: Book, m: Mandate, broker: Broker) -> None:
    """Allow investigation after stop or expiry. No order creation or cancellation."""
    with book.exclusive():
        book.open(m)
        prior = book.entry("sell") or book.entry("buy")
        if prior is None:
            raise FoundryError("manual_empty", "There is no order to reconcile.", 409)
        receipt = broker.lookup(prior.ticket)
        if receipt is None:
            raise FoundryError(
                "manual_unknown", "No broker match. Do not resubmit.", 409
            )
        book.observe(prior.ticket, receipt)
        snap = broker.snapshot()
        require(
            snap.environment == m.environment
            and snap.symbol == m.symbol
            and snap.open_orders == 0
            and timedelta(0)
            <= now() - snap.account.observed_at
            < timedelta(seconds=10),
            "manual_break",
            "Recheck the account and working orders.",
        )
        book.observe(prior.ticket, receipt, account=snap.account)
