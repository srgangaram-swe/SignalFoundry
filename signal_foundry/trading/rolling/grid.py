"""Aligned five-minute examples. Only this module can inspect future price bars."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.local_data import LocalPlan, local_bars
from signal_foundry.trading.market_time import MINUTE
from signal_foundry.trading.models import Bar
from signal_foundry.trading.rehearsal import BUFFER, LAG
from signal_foundry.trading.rolling.contracts import (
    CADENCE,
    EXTENDED,
    EXTENDED_HISTORY,
    HISTORY,
    HORIZON,
)

Array = NDArray[np.float64]
POOL = 120
LOOKBACK = 20
BPS = 10_000


@dataclass(frozen=True)
class Relation:
    covariance: Array
    correlation: Array
    weights: Array
    last: Array
    move: float
    count: int

    def features(self) -> tuple[float, ...]:
        """Cross-sectional inputs. Price levels and future returns are excluded."""
        return (
            *self.last[1:],
            *self.correlation[0, 1:],
            *self.covariance[0, 1:],
            self.move,
            float(self.last[0] - self.move),
        )


def relationship(returns: Array) -> Relation:
    """Rows are simultaneous five-minute returns in bp, focal name first.

    Display the sample covariance. Shrink only the two-peer projection and
    solve the linear system directly. A constant column carries no signal.
    """
    if (
        returns.ndim != 2
        or returns.shape[1] != 3
        or not 2 <= len(returns) <= POOL
        or not np.isfinite(returns).all()
    ):
        raise FoundryError("peer_window", "Expected two to 120 complete triples.")
    centered = returns - returns.mean(axis=0)
    centered[:, np.ptp(returns, axis=0) == 0] = 0
    cov = centered.T @ centered / (len(returns) - 1)
    cov = (cov + cov.T) * 0.5
    scale = np.sqrt(np.diag(cov))
    denom = np.outer(scale, scale)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    corr = np.clip(corr, -1, 1)
    shrunk = 0.9 * cov + 0.1 * np.diag(np.diag(cov))
    weights = np.linalg.solve(shrunk[1:, 1:] + 1e-8 * np.eye(2), shrunk[1:, 0])
    return Relation(
        cov, corr, weights, returns[-1], float(weights @ returns[-1, 1:]), len(returns)
    )


@dataclass(frozen=True)
class Inputs:
    at: datetime
    own: tuple[float, ...]
    relation: Relation
    reference: float
    previous_low: float
    previous_high: float

    def row(self, peers: bool) -> tuple[float, ...]:
        return self.own + (self.relation.features() if peers else ())


@dataclass(frozen=True)
class Sample:
    """Features and labels are separate. A learner receives only Inputs at test time."""

    features: Inputs
    exit_at: datetime
    target: float
    center: float
    low: float
    high: float


@dataclass(frozen=True)
class Fold:
    training: tuple[Sample, ...]
    test: tuple[Sample, ...]


def aligned(
    plan: LocalPlan, directory: Path, symbol: str
) -> dict[str, tuple[Bar, ...]]:
    """Require a shared exchange clock, even during training and calibration."""
    if (
        len(plan.symbols) != 3
        or symbol not in plan.symbols
        or plan.window != LOOKBACK
        or len(plan.sessions) > 15
        or not 1 <= sum(s.opening >= plan.selection_end for s in plan.sessions) <= 6
    ):
        raise FoundryError(
            "rolling_profile",
            "Use three symbols, a 20-minute window, at most 15 sessions "
            "and one to six later sessions.",
            409,
        )
    ordered = (symbol, *(s for s in plan.symbols if s != symbol))
    clock = tuple(
        s.opening + i * MINUTE
        for s in plan.sessions
        for i in range((s.closing - s.opening) // MINUTE)
    )
    bars = {}
    for name in ordered:
        _, records = local_bars(directory, plan, name)
        if len(records) != len(clock) or any(
            b.at != at or b.volume <= 0 for at, b in zip(clock, records, strict=True)
        ):
            raise FoundryError(
                "peer_gap",
                "All three symbols need each scheduled minute and positive volume.",
                409,
            )
        bars[name] = records
    return bars


def _features(t: int, bars: tuple[Bar, ...], closes: Array, rel: Relation) -> Inputs:
    end = t - LAG
    window = bars[end - LOOKBACK : end]
    values = closes[end - LOOKBACK : end, 0]
    low = float(min(b.low for b in window))
    high = float(max(b.high for b in window))
    ref = float(values[-1])
    volume = np.array([float(b.volume) for b in window])
    own = (
        *(float(BPS * (ref / values[-1 - k] - 1)) for k in (1, 5, 10, 15)),
        float(BPS * (ref / values.mean() - 1)),
        float(BPS * np.std(np.diff(values) / values[:-1], ddof=1)),
        BPS * (high - low) / ref,
        float(volume[-5:].mean() / volume.mean()),
        t / 390,
    )
    return Inputs(bars[t].at, own, rel, ref, low, high)


def _samples(
    bars: tuple[Bar, ...], closes: Array, history: deque[Array], horizon: int
) -> Iterator[Sample]:
    # The first two paired returns are known before the first forecast.
    # Always restart the endpoints at the new open to remove overnight jumps.
    for end in range(2 * HORIZON - 1, len(bars), HORIZON):
        history.append(BPS * (closes[end] / closes[end - HORIZON] - 1))
        t = end + 1 + LAG
        if end + 1 < LOOKBACK or t + horizon > len(bars) - BUFFER:
            continue
        x = _features(t, bars, closes, relationship(np.stack(history)))
        future = bars[t : t + horizon]
        last = bars[t + horizon]
        yield Sample(
            x,
            last.at,
            BPS * (float(last.open / bars[t].open) - 1),
            BPS * (float(last.open) / x.reference - 1),
            float(min(b.low for b in future)),
            float(max(b.high for b in future)),
        )


def folds(
    plan: LocalPlan, bars: dict[str, tuple[Bar, ...]], horizon: int = HORIZON
) -> Iterator[Fold]:
    """Keep one session and the latest settled examples for each horizon.

    A label ending exactly at the next
    fit's open is still unknown. It can enter a later fit once it has settled.
    """
    if horizon not in (HORIZON, EXTENDED):
        raise ValueError("Unsupported time horizon")
    limit = HISTORY if horizon == HORIZON else EXTENDED_HISTORY
    history: deque[Array] = deque(maxlen=POOL)
    past: deque[Sample] = deque(maxlen=limit + horizon // HORIZON)
    offset = 0
    for session in plan.sessions:
        size = (session.closing - session.opening) // MINUTE
        series = [records[offset : offset + size] for records in bars.values()]
        closes = np.array([[float(b.close) for b in records] for records in series]).T
        offset += size
        rows = tuple(_samples(series[0], closes, history, horizon))
        if not rows:
            raise FoundryError(
                "rolling_short", "Session too short for a complete forecast.", 409
            )
        for start in range(0, len(rows), CADENCE // HORIZON):
            chunk = rows[start : start + CADENCE // HORIZON]
            if session.opening >= plan.selection_end:
                yield _fold(past, chunk, limit)
            past.extend(chunk)


def _fold(
    past: Sequence[Sample] | deque[Sample], test: tuple[Sample, ...], limit: int
) -> Fold:
    training = tuple(r for r in past if r.exit_at < test[0].features.at)[-limit:]
    if len(training) < 96:
        raise FoundryError(
            "rolling_history",
            "At least 96 completed examples are required before testing.",
            409,
        )
    return Fold(training, test)
