"""Bounded, non-executable evidence from a pace study."""

from __future__ import annotations

from decimal import Decimal
from itertools import product
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from signal_foundry.trading.models import Digest, Record, Symbol
from signal_foundry.trading.pace.ceiling import block_curve
from signal_foundry.trading.pace.ledger import Signal, Strategy, debit
from signal_foundry.trading.pace.schedule import (
    ACCOUNTS,
    COUNT,
    INTERVAL,
    LOOKBACK,
    MAX_TRIPS,
    RULES,
)
from signal_foundry.trading.pace.scores import Session
from signal_foundry.trading.policy_lab.contracts import Toolchain
from signal_foundry.trading.policy_lab.opening_contract import PRICE_LIMIT, Error
from signal_foundry.trading.policy_lab.plan import (
    CAPITAL,
    MINUTES,
    Backend,
    Day,
    Source,
    validate_days,
)


class PacePanel(Record):
    """One independently reset account per strategy and funding assumption."""

    version: Literal["pace-2"]
    environment: Literal["offline-simulation"]
    order_authorized: Literal[False]
    source: Source
    backend: Backend
    worker: Toolchain
    build: Digest
    plan_digest: Digest
    symbols: tuple[Symbol, ...] = Field(min_length=3, max_length=15)
    days: tuple[Day, ...] = Field(min_length=1, max_length=5)
    sessions: tuple[Session, ...] = Field(min_length=1, max_length=5)
    envelope: tuple[Error, ...] = Field(
        min_length=MAX_TRIPS + 1, max_length=MAX_TRIPS + 1
    )
    scheduled_envelope: tuple[Error, ...] = Field(
        min_length=MAX_TRIPS + 1, max_length=MAX_TRIPS + 1
    )
    books: tuple[Strategy, ...] = Field(min_length=30, max_length=30)

    @field_validator("order_authorized", mode="before")
    @classmethod
    def no_orders(cls, value: object) -> Literal[False]:
        if value is not False:
            raise ValueError("This offline test cannot authorize an order")
        return False

    @model_validator(mode="after")
    def check(self) -> Self:
        validate_days(self.days)
        n = len(self.symbols)
        if (
            len(self.days) != len(self.sessions)
            or len(set(self.symbols)) != n
            or (self.worker.xgboost is not None) != (self.backend == "xgboost")
        ):
            raise ValueError("Incomplete pace identity")
        if any(
            x.available > n * COUNT
            or x.available + x.missing > n * MINUTES
            or any(e.examples > LOOKBACK * n * (COUNT // INTERVAL) for e in x.scores)
            for x in self.sessions
        ):
            raise ValueError("Impossible sample size")
        if (
            block_curve(tuple(s.opportunities for s in self.sessions)) != self.envelope
            or block_curve(tuple(s.scheduled for s in self.sessions))
            != self.scheduled_envelope
        ):
            raise ValueError("Shared order budget disagrees")
        if tuple((b.account, b.rule) for b in self.books) != tuple(
            product(ACCOUNTS, RULES)
        ):
            raise ValueError("Incomplete strategy set")
        for k in range(len(RULES)):
            _check_pair(self.books[k], self.books[k + len(RULES)])
        _check_prices(self)
        return self


def _check_pair(settled: Strategy, immediate: Strategy) -> None:
    """Funds may change the trades only after the first rejection."""
    available = Decimal(CAPITAL)
    for first, second in zip(settled.sessions, immediate.sessions, strict=True):
        if not first.rejected:
            if first != second:
                raise ValueError("Funding comparison diverged without a cash rejection")
            available += Decimal(str(first.net or 0))
            continue
        # The first candidate skipped in the settled account must actually
        # cost more than the spendable balance at that instant. Only then
        # can different holding periods affect later trades and trip limits.
        for i, ticket in enumerate(second.orders):
            if ticket.buy is None or ticket.buy > PRICE_LIMIT:
                break
            paid = debit(ticket.buy)
            if paid > available:
                return
            if i >= len(first.orders) or first.orders[i] != ticket:
                break
            available -= paid
        raise ValueError("No matching rejection at the first funding difference")


def _check_prices(panel: PacePanel) -> None:
    """All accounts must observe the same price at the same simulated open."""
    prices: dict[tuple[int, str, int], float | None] = {}
    snapshots: dict[tuple[int, str, int], tuple[float, float, bool]] = {}
    choices: dict[tuple[int, str, int], Signal] = {}
    lows: dict[tuple[int, str, int, int], float | None] = {}
    for book in panel.books:
        if len(book.sessions) != len(panel.days):
            raise ValueError("Incorrect number of account days")
        for day, tape in enumerate(book.sessions):
            market = panel.sessions[day]
            # A hindsight trader can always take just the most profitable
            # subset of a real sequence, including before an interrupted fill.
            wins = sorted(
                (o.net for o in tape.orders if o.net is not None and o.net > 0),
                reverse=True,
            )
            running = 0.0
            for k, gain in enumerate(wins, 1):
                running += gain
                if running > market.scheduled[k] + 1e-8:
                    raise ValueError("Account exceeded the observed opportunity")
            gross = sum(
                max(0.0, o.sell - o.buy)
                for o in tape.orders
                if o.net is not None and o.sell is not None and o.buy is not None
            )
            if gross > market.frictionless + 1e-8:
                raise ValueError("Account exceeded the gross opportunity")
            for o in tape.orders:
                s = o.signal
                if s.symbol not in panel.symbols or (
                    o.status == "gap" and not market.missing
                ):
                    raise ValueError("Unknown instrument or false gap")
                if choices.setdefault((day, book.rule, s.minute), s) != s:
                    raise ValueError("Funding cannot change a simultaneous signal")
                point = (s.close, s.dip, s.bounce)
                if snapshots.setdefault((day, s.symbol, s.minute), point) != point:
                    raise ValueError("Conflicting decision inputs")
                for minute, value in ((s.minute + 1, o.buy), (s.sale, o.sell)):
                    if (
                        minute == s.minute + 1 or value is not None
                    ) and prices.setdefault((day, s.symbol, minute), value) != value:
                        raise ValueError("Conflicting fill prices")
                key = (day, s.symbol, s.minute, s.sale)
                if lows.setdefault(key, o.low) != o.low:
                    raise ValueError("Conflicting paths")


class PaceHistory(Record):
    """A short, strictly chronological series of equal-sized pace reports."""

    blocks: tuple[PacePanel, ...] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def match(self) -> Self:
        ref = self.blocks[0]
        seen: set[str] = set()
        through = ""
        for b in self.blocks:
            if (
                b.source != ref.source
                or b.build != ref.build
                or b.worker != ref.worker
                or b.backend != ref.backend
                or b.symbols != ref.symbols
                or len(b.days) != len(ref.days)
                or b.plan_digest in seen
                or b.days[0] <= through
            ):
                raise ValueError("Overlapping or mixed pace studies")
            through = b.days[-1]
            seen.add(b.plan_digest)
        return self
