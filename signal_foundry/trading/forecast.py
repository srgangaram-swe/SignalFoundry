"""A fixed research model. No broker types, mutable account state or order calls.

At boundary t the last observed minute started at t-1. Leave [t,t+1) for
processing. Use the opens at t+1 and t+6 as illustrative entry and exit.
Sample once every six minutes so holdings do not overlap. Every row is built
inside one exchange session. A missing, unpriced window is counted, never
imputed as a cash return. This is a simulation, not evidence of executable fills.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from statistics import fmean
from typing import Literal

from pydantic import Field, FiniteFloat

from signal_foundry.boundary import FoundryError, encode
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import (
    Bar,
    DailyResult,
    Digest,
    ForecastScore,
    Record,
    StudyPlan,
    Symbol,
    SymbolStudy,
)

LAG = 1
HOLD = 5
STEP = LAG + HOLD
BUFFER = 10
RIDGE = 0.1
WARMUP_DAYS = 3


@dataclass(frozen=True, slots=True)
class Sample:
    at: datetime
    x: float
    entry: Decimal
    exit: Decimal

    @property
    def y(self) -> float:
        return float(10000 * (self.exit - self.entry) / self.entry)


@dataclass(frozen=True, slots=True)
class Day:
    date: str
    samples: tuple[Sample, ...]
    missing: int


class Fit(Record):
    """Closed-form one-feature ridge with unpenalized intercept, in bps."""

    method: Literal["deviation-ridge-1"] = "deviation-ridge-1"
    symbol: Symbol
    training_digest: Digest
    samples: int = Field(ge=1, le=20000)
    center: FiniteFloat
    scale: FiniteFloat = Field(gt=0)
    intercept: FiniteFloat
    slope: FiniteFloat

    def predict(self, x: float) -> float:
        value = self.intercept + self.slope * ((x - self.center) / self.scale)
        if not math.isfinite(value):
            raise FoundryError("forecast_range", "Prediction is outside finite range.")
        return value


def feature(bars: tuple[Bar, ...]) -> float:
    """Last close's distance in bps from the window mean. Uses no future prices."""
    if len(bars) < 2 or any(b.volume <= 0 for b in bars):
        raise FoundryError("feature_window", "Expected a traded minute at every step.")
    total = sum((bar.close for bar in bars), Decimal(0))
    return float((bars[-1].close * len(bars) / total - 1) * 10000)


def hurdle(plan: StudyPlan) -> float:
    """Solve exit*(1-fee) > entry*(1+fee), then require a margin in bps."""
    fee = plan.cost_bps_per_side
    return 2 * fee / (1 - fee / 10000) + plan.threshold_bps


def on_schedule(
    opening: datetime, closing: datetime, at: datetime, window: int
) -> bool:
    first = opening + window * MINUTE
    return (
        first <= at
        and at + (STEP + BUFFER) * MINUTE <= closing
        and (at - first) % (STEP * MINUTE) == timedelta(0)
    )


def windows(session: Session, by_time: dict[datetime, Bar], window: int) -> Day:
    """One pass on a fixed grid. Reject incomplete features, entry or holding path."""
    start, close = session.opening, session.closing
    t = start + window * MINUTE
    samples: list[Sample] = []
    missing = 0
    while on_schedule(start, close, t, window):
        # Entire path must be priced, including the delayed exit. Any absence
        # may be informative, so report its count alongside conditional results.
        path = tuple(
            by_time[t + i * MINUTE]
            for i in range(-window, STEP + 1)
            if t + i * MINUTE in by_time
        )
        if len(path) != window + STEP + 1 or any(b.volume <= 0 for b in path):
            missing += 1
        else:
            samples.append(
                Sample(
                    t, feature(path[:window]), path[window + LAG].open, path[-1].open
                )
            )
        t += STEP * MINUTE
    if not samples:
        raise FoundryError(
            "study_coverage", "No complete windows on " + session.day + "."
        )
    return Day(session.day, tuple(samples), missing)


def fit(symbol: str, samples: list[Sample]) -> Fit:
    """O(n) two-pass centered fit. A constant signal predicts the training mean."""
    if not samples:
        raise FoundryError("study_sample", "Cannot fit an empty training interval.")
    center = fmean(row.x for row in samples)
    average = fmean(row.y for row in samples)
    scale = math.sqrt(fmean((row.x - center) ** 2 for row in samples))
    # Avoid amplifying roundoff for effectively constant inputs.
    constant = scale <= max(math.ulp(center) * 2, 1e-12)
    slope = (
        0.0
        if constant
        else (
            fmean((row.x - center) / scale * (row.y - average) for row in samples)
            / (1 + RIDGE)
        )
    )
    history = hashlib.sha256()
    for row in samples:
        history.update(
            encode([row.at.isoformat(), row.x, str(row.entry), str(row.exit)])
        )
    return Fit(
        symbol=symbol,
        training_digest=history.hexdigest(),
        samples=len(samples),
        center=center,
        scale=1.0 if constant else scale,
        intercept=average,
        slope=slope,
    )


def _errors(
    model: Fit, rows: list[Sample] | tuple[Sample, ...]
) -> list[tuple[float, float]]:
    return [(abs(model.predict(s.x) - s.y), abs(s.y)) for s in rows]


def _score(errors: list[tuple[float, float]]) -> ForecastScore:
    return ForecastScore(
        count=len(errors),
        mae_bps=fmean(p for p, _ in errors),
        zero_mae_bps=fmean(z for _, z in errors),
    )


def _replay(day: Day, model: Fit, plan: StudyPlan) -> DailyResult:
    """One share per disjoint window, identical prices and fees for the baseline."""
    gross = turnover = baseline = Decimal(0)
    trades = 0
    threshold = hurdle(plan)
    fee = Decimal(plan.cost_bps_per_side) / 10000
    for row in day.samples:
        pnl = row.exit - row.entry
        size = row.entry + row.exit
        baseline += pnl - size * fee
        if model.predict(row.x) > threshold:
            trades += 1
            gross += pnl
            turnover += size
    return DailyResult(
        date=day.date,
        samples=len(day.samples),
        missing=day.missing,
        trades=trades,
        gross=float(gross),
        turnover=float(turnover),
        net=float(gross - fee * turnover),
        always_enter_net=float(baseline),
    )


def _drawdown(rows: tuple[DailyResult, ...]) -> float:
    equity = peak = trough = 0.0
    for row in rows:
        equity += row.net
        peak = max(peak, equity)
        trough = min(trough, equity - peak)
    return trough


class StudyResult(Record):
    """Private artifact. The browser receives only the score with recent dates."""

    data_identity: Digest
    model: Fit
    score: SymbolStudy
    daily: tuple[DailyResult, ...] = Field(min_length=1, max_length=366)


def study_symbol(
    symbol: str,
    data_identity: str,
    bars: tuple[Bar, ...],
    sessions: tuple[Session, ...],
    plan: StudyPlan,
) -> StudyResult:
    """Fit only on earlier sessions. No selection on validation or test results.

    Cost is O(B + S*W + D*N), where B <= 20,000 input bars, S is the number
    of scheduled windows, W <= 120 minutes, D <= 366 dates and N is the number
    of training windows. Expanding validation re-fits once per training date,
    without materializing a fold matrix. Memory is O(B + N + D + W).
    """
    if symbol not in plan.symbols or not 1 <= len(bars) <= 20000:
        raise FoundryError("study_sample", "Invalid instrument or number of bars.")
    if any(
        b.at.second or b.at.microsecond or not plan.start <= b.at < plan.end
        for b in bars
    ) or any(a.at >= b.at for a, b in zip(bars, bars[1:], strict=False)):
        raise FoundryError(
            "study_order", "Expected ordered minute bars in the frozen plan."
        )
    by_time = {b.at: b for b in bars}
    training: list[Sample] = []
    validation: list[tuple[float, float]] = []
    missing = 0
    for i, session in enumerate(sessions):
        if session.closing > plan.selection_end:
            break
        day = windows(session, by_time, plan.window)
        if i >= WARMUP_DAYS:
            validation.extend(_errors(fit(symbol, training), day.samples))
        training.extend(day.samples)
        missing += day.missing
    if not validation:
        raise FoundryError("study_split", "No expanding validation session.")
    frozen = fit(symbol, training)
    test = [
        windows(s, by_time, plan.window)
        for s in sessions
        if s.opening >= plan.selection_end
    ]
    if not test:
        raise FoundryError("study_split", "No unseen session.")
    errors = [error for d in test for error in _errors(frozen, d.samples)]
    daily = tuple(_replay(d, frozen, plan) for d in test)
    gross = math.fsum(d.gross for d in daily)
    fees = math.fsum(d.turnover for d in daily) * plan.cost_bps_per_side / 10000
    score = SymbolStudy(
        symbol=symbol,
        bars=len(bars),
        model_identity=frozen.identity,
        training=_score(_errors(frozen, training)),
        validation=_score(validation),
        holdout=_score(errors),
        missing_training=missing,
        missing_test=sum(d.missing for d in daily),
        trades=sum(d.trades for d in daily),
        turnover=math.fsum(d.turnover for d in daily),
        gross=gross,
        net=math.fsum(d.net for d in daily),
        net_double_cost=gross - 2 * fees,
        net_triple_cost=gross - 3 * fees,
        always_enter_net=math.fsum(d.always_enter_net for d in daily),
        worst_day=min(d.net for d in daily),
        best_day=max(d.net for d in daily),
        drawdown=_drawdown(daily),
        recent=daily[-10:],
    )
    return StudyResult(
        data_identity=data_identity, model=frozen, score=score, daily=daily
    )
