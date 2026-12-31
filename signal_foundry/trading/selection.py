"""Research-only cost bands for the two saved rules.

Fit the nearest-rank 90th percentile of absolute distance from a trailing
mean on completed earlier days. Enter only outside both that band and the
cost floor. Exit at a crossing of the mean or the original daily cutoff.
The browser cannot choose a threshold or change execution limits.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from heapq import heappop, heappush
from typing import Literal

from pydantic import Field, FiniteFloat

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.forecast import WARMUP_DAYS
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import Bar, Limits, Record, Rule, StudyPlan
from signal_foundry.trading.rehearsal import (
    BUFFER,
    LAG,
    RULES,
    ExecutionBook,
    replay_session,
)

Variant = Literal["selective_momentum", "selective_reversion"]
VARIANTS: dict[Rule, Variant] = {
    "momentum": "selective_momentum",
    "mean_reversion": "selective_reversion",
}


class Fold(Record):
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    training_days: int = Field(ge=WARMUP_DAYS, le=365)
    band_bps: int = Field(ge=1)
    momentum: FiniteFloat
    mean_reversion: FiniteFloat
    selective_momentum: FiniteFloat
    selective_reversion: FiniteFloat


class Calibration(Record):
    method: Literal["prior-p90-cost-floor-v1"] = "prior-p90-cost-floor-v1"
    training_days: int = Field(ge=WARMUP_DAYS + 1, le=365)
    training_windows: int = Field(ge=1, le=20000)
    band_bps: int = Field(ge=1)
    validation: tuple[Fold, ...] = Field(min_length=1, max_length=365)


@dataclass
class _Band:
    """Keep ceil(0.9 n) observations in a max heap, the remainder in a min heap."""

    lower: list[int] = field(default_factory=list)
    upper: list[int] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.lower) + len(self.upper)

    def add(self, distance: Decimal) -> None:
        # Rounding up commutes with a nearest-rank quantile.
        bps = int(abs(distance).to_integral_value(rounding=ROUND_CEILING))
        heappush(self.lower, -bps)
        heappush(self.upper, -heappop(self.lower))
        if len(self.lower) < (9 * self.count + 9) // 10:
            heappush(self.lower, -heappop(self.upper))

    def threshold(self, plan: StudyPlan) -> int:
        if not self.lower:
            raise FoundryError("backtest_gap", "No earlier windows for calibration.")
        return max(plan.threshold_bps, 3 * plan.cost_bps_per_side, -self.lower[0])

    def learn(self, day: Session, data: dict[datetime, Bar], plan: StudyPlan) -> None:
        """Use the same completed windows as the execution loop, excluding cutoff."""
        at = day.opening
        last = day.closing - (BUFFER + LAG + 1) * MINUTE
        window: deque[Decimal] = deque()
        total = Decimal(0)
        while at < last:
            b = data.get(at)
            if b is None or b.volume <= 0:
                raise FoundryError("backtest_gap", "Incomplete calibration day.", 409)
            window.append(b.close)
            total += b.close
            if len(window) > plan.window:
                total -= window.popleft()
            if len(window) == plan.window:
                self.add((b.close / (total / plan.window) - 1) * 10000)
            at += MINUTE


def _advance(
    book: ExecutionBook,
    day: Session,
    data: dict[datetime, Bar],
    plan: StudyPlan,
    rule: Rule,
    band: int | None,
) -> float:
    before = book.net
    replay_session(book, day, data, plan, rule, research_band=band)
    if book.halted or book.missing or book.entry:
        raise FoundryError(
            "backtest_gap", "Incomplete cost comparison. Check the study.", 409
        )
    return float(book.net - before)


def calibrate(
    plan: StudyPlan,
    sessions: tuple[Session, ...],
    bars: tuple[Bar, ...],
    limits: Limits,
    fee: Decimal,
) -> Calibration:
    """O(n log n) total time and O(n) memory including the bounded minute index.

    No overlapping overnight labels. Each validation session runs before any
    of its prices update the band. Held-out bars never enter this index.
    """
    earlier = {b.at: b for b in bars if b.at < plan.selection_end}
    days = [s for s in sessions if s.closing <= plan.selection_end]
    band = _Band()
    original = {r: ExecutionBook(limits, fee) for r in RULES}
    candidate = {r: ExecutionBook(limits, fee) for r in RULES}
    folds = []
    for i, day in enumerate(days):
        if i >= WARMUP_DAYS:
            cutoff = band.threshold(plan)
            baseline = {
                r: _advance(original[r], day, earlier, plan, r, None) for r in RULES
            }
            trial = {
                r: _advance(candidate[r], day, earlier, plan, r, cutoff) for r in RULES
            }
            folds.append(
                Fold(
                    day=day.day,
                    training_days=i,
                    band_bps=cutoff,
                    momentum=baseline["momentum"],
                    mean_reversion=baseline["mean_reversion"],
                    selective_momentum=trial["momentum"],
                    selective_reversion=trial["mean_reversion"],
                )
            )
        band.learn(day, earlier, plan)
    return Calibration(
        training_days=len(days),
        training_windows=band.count,
        band_bps=band.threshold(plan),
        validation=tuple(folds),
    )


def challengers(
    plan: StudyPlan,
    days: tuple[Session, ...],
    valid: dict[datetime, Bar],
    limits: Limits,
    fee: Decimal,
    calibration: Calibration,
) -> dict[Variant, ExecutionBook]:
    """Freeze both entries once. No test-time updates or champion selection."""
    output: dict[Variant, ExecutionBook] = {}
    for rule in RULES:
        book = ExecutionBook(limits, fee)
        for day in days:
            _advance(book, day, valid, plan, rule, calibration.band_bps)
        output[VARIANTS[rule]] = book
    return output
