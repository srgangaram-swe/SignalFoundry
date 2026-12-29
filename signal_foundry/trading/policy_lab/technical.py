"""Paired first-hour forecasts and one-share simulations. Never a broker client."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from signal_foundry.trading.policy_lab.boost import bagged
from signal_foundry.trading.policy_lab.features import BP
from signal_foundry.trading.policy_lab.indicators import (
    EXTRA,
    PERIOD,
    features,
    relative_volume,
)
from signal_foundry.trading.policy_lab.opening import OneTrip, observed_best
from signal_foundry.trading.policy_lab.opening_contract import (
    EXIT,
    HISTORY,
    HOUR,
    LATE,
    TECH,
)
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, MINUTES, SEED, Plan
from signal_foundry.trading.policy_lab.technical_contract import (
    Reading,
    TechnicalDay,
    TechnicalFit,
    selections,
)


def returns(day: Array) -> Array:
    """Only for prior training labels or after all picks have been frozen."""
    return (day[:, EXIT, 0] / day[:, LATE, 0] - 1) * BP


def accuracy(y: Array, price: Array, augmented: Array) -> TechnicalFit:
    """Use raw endpoint returns, including training outliers after fitting."""
    return TechnicalFit(
        rows=len(y),
        zero=float(np.mean(np.abs(y))),
        price=float(np.mean(np.abs(price - y))),
        augmented=float(np.mean(np.abs(augmented - y))),
        blend=float(np.mean(np.abs((price + augmented) / 2 - y))),
    )


def _eligible(hour: Array) -> np.ndarray[Any, np.dtype[np.int64]]:
    indices = np.flatnonzero(
        np.isfinite(hour).all((1, 2)) & (hour[:, -1, 3] <= ENTRY_CAP)
    )
    return indices


def _training(prior: Array) -> tuple[Array, Array, Array]:
    """Build the settled sample from complete first hours and observed endpoints."""
    xs = []
    ys = []
    groups = []
    for index, session in enumerate(prior):
        hour = session[:, :HOUR]
        ids = _eligible(hour)
        y = returns(session)
        keep = ids[np.isfinite(y[ids])]
        if len(keep):
            xs.append(features(hour)[keep])
            ys.append(y[keep])
            groups.append(np.full(len(keep), index, dtype=float))
    if not xs:
        raise ValueError("Missing first-hour training data")
    return np.vstack(xs), np.concatenate(ys), np.concatenate(groups)


def forecast(
    plan: Plan, when: str, prior: Array, hour: Array
) -> tuple[tuple[Reading, ...], TechnicalFit]:
    """Fit two synchronized sets of trees using the same resampled days.

    Today's entire input is a 60-minute prefix. Training windows are bounded
    by 20×15 examples. Four bags per view share seeds and labels. Each bag
    fits its own preprocessing before looking at any test features.
    """
    n = len(plan.symbols)
    if prior.shape != (HISTORY, n, MINUTES, 5) or hour.shape != (n, HOUR, 5):
        raise ValueError("Expected twenty sessions and the first hour")
    x, y, groups = _training(prior)
    ids = _eligible(hour)
    today = features(hour)[ids] if len(ids) else np.empty((0, x.shape[1]))
    full = np.vstack((x, today))
    seed = SEED + date.fromisoformat(when).toordinal()
    predictions = bagged(
        plan.backend, {"price": full[:, :-EXTRA], "augmented": full}, y, groups, seed
    )
    price, augmented = predictions["price"], predictions["augmented"]
    train = accuracy(y, price[: len(y)], augmented[: len(y)])
    volume = relative_volume(prior[-PERIOD:, :, :HOUR], hour)
    rows = []
    for j, i in enumerate(ids):
        rsi, macd, hist, gap, atr, move, share = today[j, -EXTRA:]
        rows.append(
            Reading(
                symbol=plan.symbols[i],
                close=float(hour[i, -1, 3]),
                rsi=float(rsi),
                macd=float(macd),
                histogram=float(hist),
                gap=float(gap),
                atr=float(atr),
                move=float(move),
                share=float(share),
                relative=float(volume[i]) if np.isfinite(volume[i]) else None,
                price=float(price[len(y) + j]),
                augmented=float(augmented[len(y) + j]),
            )
        )
    return tuple(rows), train


def _outcomes(
    rows: tuple[Reading, ...], labels: Array
) -> tuple[tuple[float | None, ...], TechnicalFit | None]:
    realized = tuple(float(v) if np.isfinite(v) else None for v in labels)
    good = np.isfinite(labels)
    if not good.any():
        return realized, None
    return realized, accuracy(
        labels[good],
        np.asarray([r.price for r in rows])[good],
        np.asarray([r.augmented for r in rows])[good],
    )


def evaluate_technical(plan: Plan, bars: Array) -> tuple[TechnicalDay, ...]:
    """Lock the choices before exposing the simulator to the remaining minutes."""
    if (
        bars.shape != (len(plan.days), len(plan.symbols), MINUTES, 5)
        or len(plan.days) != HISTORY + plan.test_days
    ):
        raise ValueError("Incorrect technical study dimensions")
    accounts = [OneTrip(k) for k in TECH]
    indices = {s: i for i, s in enumerate(plan.symbols)}
    days = []
    for i in range(HISTORY, len(bars)):
        day = bars[i]
        rows, train = forecast(plan, plan.days[i], bars[i - HISTORY : i], day[:, :HOUR])
        choices = selections(rows)
        orders = []
        for account in accounts:
            pick = choices[account.method]
            idx = None if pick is None else indices[pick.symbol]
            orders.append(account.decide(plan.symbols, day, idx, None))
        realized, test = _outcomes(
            rows, returns(day)[[indices[x.symbol] for x in rows]]
        )
        days.append(
            TechnicalDay(
                train=train,
                test=test,
                signals=rows,
                realized=realized,
                missing=int(np.isnan(day[:, :, 0]).sum()),
                observed=observed_best(day[:, :, 0]),
                orders=tuple(orders),
            )
        )
    return tuple(days)
