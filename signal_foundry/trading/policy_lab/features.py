"""Make one row per stock and decision. Keep all realized outcomes separate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from signal_foundry.trading.policy_lab.panel import Array, Event, instant, signals
from signal_foundry.trading.policy_lab.plan import (
    ARRIVALS,
    ENTRY_CAP,
    HOLD,
    LAST_DELAY,
    LOOKBACK,
    Plan,
)

BP = 1e4


def ranks(a: Array) -> Array:
    """Midranks put ties together. Stable under permutations of the stock list."""
    _, idx, counts = np.unique(a, return_inverse=True, return_counts=True)
    return np.asarray((np.cumsum(counts) - (counts + 1) / 2)[idx], dtype=float)


def cross_section(history: Array, minute: int) -> tuple[Array, Array]:
    """Only the preceding 20 completed bars enter a decision at minute t."""
    subset = history[np.isfinite(history).all(axis=(1, 2))]
    if not len(subset):
        raise ValueError("No stock has a complete lookback")
    close = subset[:, :, 3]
    last = close[:, -1]
    log_returns = np.diff(np.log(close), axis=1) * BP
    center = log_returns.mean(axis=0)
    residuals = log_returns - log_returns.mean(axis=1, keepdims=True)
    market = center - center.mean()
    cov = residuals @ market / len(market)
    sigma = log_returns.std(axis=1)
    corr = cov / np.maximum(1e-8, sigma * center.std())
    hi = subset[:, :, 1].max(axis=1)
    lo = subset[:, :, 2].min(axis=1)
    volume = subset[:, :, 4]
    weighted = (volume * close).sum(axis=1) / volume.sum(axis=1)
    move = BP * (last / subset[:, 0, 0] - 1)
    fast = BP * (last / close[:, -6] - 1)
    activity = volume[:, -5:].sum(axis=1) / volume.sum(axis=1)
    vs_market = move - move.mean()
    rank_denom = max(1, len(move) - 1)
    vector = np.column_stack(
        (
            move,
            fast,
            BP * (last / close[:, -2] - 1),
            sigma,
            BP * (hi - lo) / last,
            (last - lo) / np.maximum(hi - lo, 1e-8),
            BP * (last / weighted - 1),
            activity,
            cov,
            corr,
            vs_market,
            fast - fast.mean(),
            ranks(move) / rank_denom,
            ranks(sigma) / rank_denom,
            ranks(activity) / rank_denom,
            np.full(len(move), minute / 390),
            np.full(len(move), move.mean()),
            np.full(len(move), move.std()),
        )
    )
    active = np.isfinite(history).all(axis=(1, 2))
    X = np.full((len(history), vector.shape[1]), np.nan)
    X[active] = vector
    return X, history[:, -1, 3]


def timing_states(day: Array, minute: int) -> Array:
    """At delay k the last available bar is t+k-1. Arrival is t+k+1.

    Return one bounded input for each deferral. No future price, planned
    execution cost, whole-day volume, or eventual action enters the state.
    """
    base = day[:, minute - 1, 3]
    result = []
    for k in range(LAST_DELAY):
        part = day[:, minute + k - 5 : minute + k, :]
        c = part[:, -1, 3]
        r1 = BP * (c / part[:, -2, 3] - 1)
        r5 = BP * (c / part[:, 0, 0] - 1)
        drift = BP * (c / base - 1)
        width = BP * (part[:, :, 1].max(1) - part[:, :, 2].min(1)) / c
        activity = part[:, -1, 4] / part[:, :, 4].mean(1)
        result.append(
            np.column_stack(
                (
                    np.ones(len(day)),
                    np.full(len(day), k / 4),
                    np.tanh(r1 / 5),
                    np.tanh(r5 / 10),
                    np.tanh(drift / 10),
                    np.tanh(width / 20),
                    np.tanh(activity - 1),
                )
            )
        )
    return np.stack(result, axis=1)


@dataclass(frozen=True)
class Grid:
    times: tuple[datetime, ...]
    features: Array
    reference: Array
    events: Array
    timing: Array
    # The following two arrays are labels. Access only once the label is known.
    returns: Array
    costs: Array


def grid(plan: Plan, bars: Array, events: tuple[Event, ...]) -> Grid:
    """Rows are ordered by date and decision. Mark missing labels explicitly."""
    times = []
    x = []
    p = []
    y = []
    moves = []
    states = []
    for stamp, day in zip(plan.days, bars, strict=True):
        for buy in ARRIVALS:
            t = buy - 1
            times.append(instant(stamp, t))
            vec, price = cross_section(day[:, t - LOOKBACK : t], t)
            vec[price > ENTRY_CAP] = np.nan
            x.append(vec)
            p.append(price)
            states.append(timing_states(day, t))
            window = day[:, buy : buy + HOLD + 1]
            outcome = BP * (window[:, -1, 0] / window[:, 0, 0] - 1)
            y.append(np.where(np.isfinite(window).all(axis=(1, 2)), outcome, np.nan))
            moves.append(window[:, : LAST_DELAY + 1, 0])
    return Grid(
        tuple(times),
        np.stack(x),
        np.stack(p),
        signals(events, plan.symbols, tuple(times)),
        np.stack(states),
        np.stack(y),
        np.stack(moves),
    )
