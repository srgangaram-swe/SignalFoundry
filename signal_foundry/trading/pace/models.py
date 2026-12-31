"""Keep later labels outside training. Change only the spectral inputs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

import numpy as np

from signal_foundry.trading.pace.features import Rows, labels, observe
from signal_foundry.trading.pace.schedule import (
    HORIZONS,
    INTERVAL,
    LOOKBACK,
    VIEWS,
    View,
)
from signal_foundry.trading.pace.scores import ErrorScore
from signal_foundry.trading.policy_lab.boost import bagged
from signal_foundry.trading.policy_lab.features import ranks
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import SEED, Backend


@dataclass(frozen=True)
class Settled:
    day: int
    rows: Rows
    targets: Array


@dataclass(frozen=True)
class Model:
    view: View
    forecasts: Array
    errors: tuple[float, float]
    examples: tuple[int, int]


def historical(when: str, day: Array) -> Settled:
    """Rotate the training grid by calendar date instead of favoring one minute."""
    stamp = date.fromisoformat(when).toordinal()
    rows = observe(day, offset=(SEED + stamp) % INTERVAL)
    return Settled(stamp, rows, labels(day, rows))


def matrix(rows: Rows, view: View) -> Array:
    """Share time-domain features. Each candidate adds just its named columns."""
    if view == "time":
        return rows.time
    extra: tuple[Array, ...]
    if view == "multi":
        extra = (rows.st16, rows.st32, rows.st64)
    elif view == "power":
        extra = (rows.st64, rows.delta)
    elif view == "phase":
        extra = (rows.st64, rows.delta, rows.angles)
    else:
        extra = (getattr(rows, view),)
    return np.column_stack((rows.time, *extra))


def _stack(rows: Rows, view: View) -> Array:
    x = matrix(rows, view)
    return np.column_stack((np.repeat(x, 2, axis=0), np.tile(HORIZONS, len(x))))


def fit(
    backend: Backend, prior: list[Settled], when: str, today: Rows
) -> Iterator[Model]:
    """At most 36k training and 9k test rows. Retain one candidate at a time.

    Every candidate sees the same row keys and bootstrapped dates. Only
    training labels are read here. Raw hold-period returns stay in basis points.
    """
    days = [d.day for d in prior]
    stamp = date.fromisoformat(when).toordinal()
    if len(prior) != LOOKBACK or days != sorted(set(days)) or days[-1] >= stamp:
        raise ValueError("Need twenty distinct earlier training dates")
    y = np.vstack([d.targets for d in prior]).reshape(-1)
    observed = np.isfinite(y)
    groups = np.repeat(np.asarray(days, dtype=float), [len(d.rows) * 2 for d in prior])[
        observed
    ]
    horizon = np.tile(HORIZONS, len(y) // 2)[observed]
    y = y[observed]
    indices = [horizon == h for h in HORIZONS]
    counts = (int(indices[0].sum()), int(indices[1].sum()))
    if min(counts) < 32:
        raise ValueError("Insufficient observed training endpoints")
    for view in VIEWS:
        x = np.vstack([_stack(d.rows, view) for d in prior])[observed]
        all_rows = np.vstack([x, _stack(today, view)])
        pred = bagged(backend, {view: all_rows}, y, groups, SEED + stamp)[view]
        residual = np.abs(pred[: len(y)] - y)
        errors = (
            float(residual[indices[0]].mean()),
            float(residual[indices[1]].mean()),
        )
        yield Model(view, pred[len(y) :].reshape((-1, 2)), errors, counts)


def _ranks(rows: Rows, y: Array, pred: Array) -> tuple[int, float | None]:
    """Average the within-minute Spearman coefficients, skipping constant ties."""
    valid = np.isfinite(y)
    edges = np.flatnonzero(np.diff(rows.minute[valid])) + 1
    actual = np.split(y[valid], edges)
    estimated = np.split(pred[valid], edges)
    values = []
    for a, b in zip(actual, estimated, strict=True):
        if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
            continue
        x = ranks(a) - (len(a) - 1) / 2
        z = ranks(b) - (len(b) - 1) / 2
        values.append((x @ z) / np.sqrt((x @ x) * (z @ z)))
    return len(values), float(np.clip(np.mean(values), -1, 1)) if values else None


def score(
    rows: Rows, actual: Array, trained: tuple[Model, ...]
) -> tuple[ErrorScore, ...]:
    result = []
    for model in trained:
        for index, h in enumerate((5, 15)):
            y = actual[:, index]
            use = np.isfinite(y)
            if not use.any():
                raise ValueError("No test endpoints")
            pred = model.forecasts[:, index]
            n, rho = _ranks(rows, y, pred)
            result.append(
                ErrorScore(
                    view=model.view,
                    hold=5 if h == 5 else 15,
                    examples=model.examples[index],
                    train=model.errors[index],
                    observations=int(use.sum()),
                    zero=float(np.abs(y[use]).mean()),
                    test=float(np.abs(y[use] - pred[use]).mean()),
                    ranked=n,
                    rank=rho,
                )
            )
    return tuple(result)
