"""Execution and scoring shared by paired single-name challengers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.backtest import MarkedPath, Tape, mark_path
from signal_foundry.trading.models import Bar, Limits
from signal_foundry.trading.rehearsal import BUFFER, LAG, ExecutionBook
from signal_foundry.trading.rolling.contracts import (
    HORIZON,
    Experiment,
    FeatureSet,
    ModelName,
)
from signal_foundry.trading.rolling.grid import Inputs
from signal_foundry.trading.rolling.learners import Models


@dataclass(frozen=True)
class Market:
    tape: Tape
    bars: tuple[Bar, ...]
    positions: dict[datetime, int]
    prices: tuple[Decimal, ...]
    starts: frozenset[int]
    ends: frozenset[int]
    threshold: int


def market(tape: Tape, records: tuple[Bar, ...], threshold: int) -> Market:
    bars = records[-len(tape.times) :]
    if (
        tape.quantity != 1
        or tuple(b.at for b in bars) != tape.times
        or tuple(float(b.open) for b in bars) != tape.prices
    ):
        raise FoundryError("rolling_clock", "Research and execution prices must match.")
    positions = {b.at: i for i, b in enumerate(bars)}
    offset = tape.window + LAG
    starts = frozenset(d.first + offset for d in tape.dates)
    # The final complete five-minute holding must finish before the close buffer.
    ends = frozenset(
        d.first
        + offset
        + ((d.last + 1 - BUFFER - d.first - offset) // HORIZON) * HORIZON
        for d in tape.dates
    )
    return Market(
        tape, bars, positions, tuple(b.open for b in bars), starts, ends, threshold
    )


def account(m: Market) -> ExecutionBook:
    return ExecutionBook(Limits(), Decimal(m.tape.fee_bps) / 10000)


@dataclass
class Account:
    book: ExecutionBook
    anchor: Decimal = field(default=Decimal(0), init=False)

    def _mark(self, bar: Bar) -> None:
        self.book.mark(bar.open, self.anchor)
        if self.book.halted:
            raise FoundryError(
                "rolling_halt", "A rolling simulation hit a risk or exit limit.", 409
            )

    def step(self, m: Market, start: int, desired: bool) -> None:
        """Mark every open including both sides of a fill. Close before the bell."""
        end = start + HORIZON
        terminal = end in m.ends
        if start in m.starts:
            self.anchor = self.book.net
        self._mark(m.bars[start])
        if desired != (self.book.entry is not None):
            self.book.fill(m.bars[start], False)
        for bar in m.bars[start : end + 1]:
            self._mark(bar)
        if terminal and self.book.entry is not None:
            self.book.fill(m.bars[end], False)
            self._mark(m.bars[end])

    def path(self, m: Market) -> MarkedPath:
        b = self.book
        if b.entry is not None:
            raise FoundryError(
                "rolling_unclosed", "End-of-session sale is missing.", 409
            )
        return mark_path(
            tuple(b.trades),
            m.positions,
            m.prices,
            b.limits,
            b.fee,
            b.decisions,
            b.size_blocks,
            b.budget_blocks,
            m.tape.dates,
        )


@dataclass
class Ledger(Account):
    model: ModelName
    features: FeatureSet
    targets: list[bool] = field(default_factory=list)
    forecasts: list[float] = field(default_factory=list)
    train_errors: list[float] = field(default_factory=list)

    def _target(
        self, x: Inputs, i: int, m: Market, fits: Models, terminal: bool
    ) -> bool:
        if self.model == "q_learning":
            return fits.policy.long(x, self.book.entry is not None, terminal)
        if self.model == "momentum":
            return x.own[4] > m.threshold
        predictions = fits.forecasts[self.model]
        if i == 0:
            self.train_errors.append(predictions.train_mae)
        estimate = float(predictions.bps[i])
        self.forecasts.append(estimate)
        return estimate > m.tape.hurdle_bps

    def advance(self, x: Inputs, i: int, m: Market, fits: Models) -> None:
        """Base each decision on the inventory that survived size checks."""
        start = m.positions[x.at]
        desired = self._target(x, i, m, fits, start + HORIZON in m.ends)
        self.targets.append(desired)
        self.book.decisions += 1
        self.step(m, start, desired)

    def report(self, m: Market) -> Experiment:
        return Experiment(
            model=self.model,
            features=self.features,
            forecasts_bps=tuple(self.forecasts) or None,
            training_mae_bps=tuple(self.train_errors) or None,
            long_targets=tuple(self.targets),
            path=self.path(m),
        )


def ledgers(m: Market, extra: tuple[ModelName, ...]) -> list[Ledger]:
    """Each row starts with the same capital, limits and empty inventory."""

    def fresh(name: ModelName, features: FeatureSet) -> Ledger:
        return Ledger(account(m), name, features)

    names: tuple[ModelName, ...] = ("neural", "histogram", *extra, "q_learning")
    rows = [fresh("momentum", "own")]
    for name in names:
        rows.extend((fresh(name, "own"), fresh(name, "peers")))
    return rows
