"""Closed-trade diagnostics on frozen test dates. No broker, intent or account.

For an open at minute m, only closes through m-2 are eligible. Each symbol
and rule has its own hypothetical book. Preserve missed observations, blocked
decisions and unresolved inventory. A missing exit never creates a cash return.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import Field, FiniteFloat

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import (
    Bar,
    Digest,
    Instant,
    Limits,
    Record,
    Rule,
    StudyPlan,
    Symbol,
)
from signal_foundry.trading.research import signal_target
from signal_foundry.trading.sizing import ZERO, check_size

RULES: tuple[Rule, Rule] = ("momentum", "mean_reversion")
BUFFER = 10
LAG = 1


class RoundTrip(Record):
    """A derived result only. Raw bars and account fields remain private."""

    entry: Instant
    exit: Instant
    gross: FiniteFloat
    cost: FiniteFloat = Field(ge=0)
    net: FiniteFloat
    reason: Literal["signal", "close"]


class RuleResult(Record):
    symbol: Symbol
    rule: Rule
    decisions: int = Field(ge=0)
    missing: int = Field(ge=0)
    size_blocks: int = Field(ge=0)
    budget_blocks: int = Field(ge=0)
    halted: Literal["gap", "exit_limit", "loss_limit"] | None
    open_since: Instant | None
    turnover: FiniteFloat = Field(ge=0)
    gross: FiniteFloat
    costs: FiniteFloat = Field(ge=0)
    net: FiniteFloat
    double_cost_net: FiniteFloat
    triple_cost_net: FiniteFloat
    drawdown: FiniteFloat = Field(le=0)
    passive_net: FiniteFloat | None
    trades: tuple[RoundTrip, ...] = Field(max_length=500)


class Rehearsal(Record):
    """Independent simulations, separate from both the forecast and broker ledger."""

    schema_version: Literal["rule-rehearsal-1"] = "rule-rehearsal-1"
    environment: Literal["historical-simulation"] = "historical-simulation"
    decision: Literal["NO_GO"] = "NO_GO"
    order_authorized: Literal[False] = False
    limits: Limits
    sessions: int = Field(ge=1, le=366)
    results: tuple[RuleResult, ...] = Field(min_length=6, max_length=10)


class ReplayView(Record):
    artifact: Digest
    simulation: Rehearsal


@dataclass(slots=True)
class ExecutionBook:
    """One independent historical budget shared by all intraday simulators."""

    limits: Limits
    fee: Decimal
    entry: tuple[datetime, Decimal] | None = None
    trades: list[RoundTrip] = field(default_factory=list)
    gross: Decimal = ZERO
    turnover: Decimal = ZERO
    peak: Decimal = ZERO
    drawdown: Decimal = ZERO
    decisions: int = 0
    missing: int = 0
    size_blocks: int = 0
    budget_blocks: int = 0
    halted: Literal["gap", "exit_limit", "loss_limit"] | None = None

    @property
    def net(self) -> Decimal:
        return self.gross - self.turnover * self.fee

    def mark(self, price: Decimal, anchor: Decimal) -> None:
        """Observe loss at each executable open. Do not synthesize a stop fill."""
        equity = self.net
        if self.entry:
            equity += self.limits.quantity * (price - self.entry[1] * (1 + self.fee))
        if max(ZERO, anchor) - equity >= self.limits.maximum_session_loss:
            self.halted = "loss_limit"

    def fill(self, bar: Bar, closing: bool) -> None:
        buying = self.entry is None
        qty = self.limits.quantity
        try:
            check_size(
                self.limits,
                delta=qty if buying else -qty,
                price=bar.open,
                held=ZERO if buying else qty,
                gross=ZERO if buying else qty * bar.open,
                available=None,
                used=2 * len(self.trades) + int(not buying),
                positions=int(not buying),
            )
        except FoundryError as exc:
            if exc.code == "notional_limit":
                self.size_blocks += 1
            elif exc.code == "order_limit":
                self.budget_blocks += 1
            else:
                raise
            if not buying:
                self.halted = "exit_limit"
            return
        if self.entry is None:
            self.entry = (bar.at, bar.open)
            return
        at, price = self.entry
        gross = (bar.open - price) * qty
        notional = (price + bar.open) * qty
        cost = notional * self.fee
        self.turnover += notional
        self.gross += gross
        self.trades.append(
            RoundTrip(
                entry=at,
                exit=bar.at,
                gross=float(gross),
                cost=float(cost),
                net=float(gross - cost),
                reason="close" if closing else "signal",
            )
        )
        self.entry = None
        self.peak = max(self.peak, self.net)
        self.drawdown = min(self.drawdown, self.net - self.peak)

    def result(self, symbol: str, passive: Decimal | None, rule: Rule) -> RuleResult:
        return RuleResult(
            symbol=symbol,
            rule=rule,
            decisions=self.decisions,
            missing=self.missing,
            size_blocks=self.size_blocks,
            budget_blocks=self.budget_blocks,
            halted=self.halted,
            open_since=self.entry[0] if self.entry else None,
            turnover=float(self.turnover),
            gross=float(self.gross),
            costs=float(self.turnover * self.fee),
            net=float(self.net),
            double_cost_net=float(self.gross - 2 * self.turnover * self.fee),
            triple_cost_net=float(self.gross - 3 * self.turnover * self.fee),
            drawdown=float(self.drawdown),
            passive_net=float(passive) if passive is not None else None,
            trades=tuple(self.trades),
        )


def replay_session(
    book: ExecutionBook,
    day: Session,
    indexed: dict[datetime, Bar],
    plan: StudyPlan,
    rule: Rule,
    *,
    research_band: int | None = None,
) -> None:
    """O(scheduled minutes) time, O(window) extra memory, no cross-day state."""
    prices: deque[Decimal] = deque()
    total = ZERO
    first = day.opening + (plan.window + LAG) * MINUTE
    finish = day.closing - BUFFER * MINUTE
    anchor = book.net
    at = day.opening
    while at <= finish and book.halted is None:
        bar = indexed.get(at)
        if bar is None or bar.volume <= 0:
            if book.entry:
                book.halted = "gap"
            if at >= first:
                book.missing += 1
            prices.clear()
            total = ZERO
        else:
            if at >= first:
                if len(prices) == plan.window + LAG:
                    book.decisions += 1
                    book.mark(bar.open, anchor)
                    # prices ends with the one-minute processing interval.
                    # The optional research band only changes the historical
                    # entry and exit thresholds. Original rule defaults stay fixed.
                    threshold = plan.threshold_bps
                    if research_band is not None:
                        threshold = 0 if book.entry else research_band
                    signal = at < finish and signal_target(
                        prices[-2],
                        (total - prices[-1]) / plan.window,
                        rule,
                        threshold,
                    )
                    if book.halted is None and bool(signal) != bool(book.entry):
                        book.fill(bar, at == finish)
                        book.mark(bar.open, anchor)
                else:
                    book.missing += 1
            prices.append(bar.close)
            total += bar.close
            if len(prices) > plan.window + LAG:
                total -= prices.popleft()
        at += MINUTE


def replay(
    symbol: str,
    bars: tuple[Bar, ...],
    sessions: tuple[Session, ...],
    plan: StudyPlan,
    limits: Limits,
) -> tuple[RuleResult, ...]:
    """Run both existing rules with a one-minute lag on complete holdout dates.

    The reference holds one share from the first possible entry to the buffer
    on each date regardless of order caps. It is unavailable if an endpoint is
    missing. A closed-trade subtotal is not a marked account valuation.
    """
    indexed = {b.at: b for b in bars if b.at >= plan.selection_end}
    fee = Decimal(plan.cost_bps_per_side) / 10000
    books = {rule: ExecutionBook(limits, fee) for rule in RULES}
    passive: Decimal | None = ZERO
    for day in sessions:
        if day.opening < plan.selection_end:
            continue
        first = indexed.get(day.opening + (plan.window + LAG) * MINUTE)
        last = indexed.get(day.closing - BUFFER * MINUTE)
        if first is None or last is None or not first.volume or not last.volume:
            passive = None
        elif passive is not None:
            passive += last.open - first.open - fee * (first.open + last.open)
        for rule, book in books.items():
            if book.halted is None:
                replay_session(book, day, indexed, plan, rule)
    return tuple(book.result(symbol, passive, rule) for rule, book in books.items())
