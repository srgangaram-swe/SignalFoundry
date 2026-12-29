"""Perfect-hindsight opportunity on observed minute opens for offline review.

The calculation knows future prices, allows sale proceeds to be reused from
the next minute, and ignores settlement and loss stops. Only the broader
comparison drops the decision clock. Neither calculation can issue orders.
Missing observations cannot supply fills.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.pace.schedule import COUNT, FIRST, HORIZONS, MAX_TRIPS
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, FEE, MINUTES

_PRICE_CAP = 100
_PRICE_SCALE = 100_000_000
_BPS = 10_000
_USD = _PRICE_SCALE * _BPS
# One impossible leg dominates even 45 maximum gains. All intermediate
# amounts lie within +/- 2 * 4,600 * 10**12 units, safely inside int64.
_PENALTY = (MAX_TRIPS + 1) * _PRICE_CAP * _USD


def _legs(
    opens: NDArray[np.float64], fee_bps: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Validate the grid and price both legs in trillionths of a dollar."""
    if type(fee_bps) is not int or not 0 <= fee_bps < _BPS:
        raise ValueError("Expected an integer fee from 0 through 9,999 basis points")
    if (
        type(opens) is not np.ndarray
        or opens.dtype != np.float64
        or opens.ndim != 2
        or not 1 <= opens.shape[0] <= 15
        or not 2 <= opens.shape[1] <= 390
    ):
        raise ValueError("Expected a float64 grid of 1–15 symbols by 2–390 minutes")
    if np.isinf(opens).any() or (opens <= 0).any():
        raise ValueError("Opens must be positive and finite or NaN for missing")

    # Filter before scaling to avoid overflow from a large ineligible price.
    prices = np.where(opens <= _PRICE_CAP, opens, 0.0)
    ticks = np.rint(prices * _PRICE_SCALE).astype(np.int64)
    if not np.array_equal(prices, ticks / _PRICE_SCALE):
        raise ValueError("Fill prices must have at most eight decimal places")
    buys = ticks * (_BPS + fee_bps)
    sales = ticks * (_BPS - fee_bps)
    buys[ticks == 0] = _PENALTY
    sales[ticks == 0] = -_PENALTY
    return buys, sales


def best_curve(
    opens: NDArray[np.float64], limit: int = MAX_TRIPS, *, fee_bps: int = FEE
) -> tuple[float, ...]:
    """Return best flat net USD for each cap from zero through limit, inclusive.

    Each trip buys and later sells one share of the same symbol. At most one
    fill is allowed per minute across the portfolio. Either leg can use a
    positive open up to $100 with at most eight decimals. NaN and higher
    opens can be crossed while holding. Each leg pays the stated fee.

    Require a float64 grid of S=1–15 symbols by T=2–390 minutes, an integer
    cap K=0–45 and an integer fee of 0–9,999 basis points. Invalid inputs
    raise ValueError. No mutation or I/O. Time O(S T (1 + K)), space O(S T + K).
    """
    if type(limit) is not int or not 0 <= limit <= MAX_TRIPS:
        raise ValueError("Expected a round-trip limit from 0 through 45")
    buys, sales = _legs(opens, fee_bps)
    minutes = opens.shape[1]
    cash = np.zeros(minutes + 1, dtype=np.int64)
    curve = [0.0]
    for _ in range(min(limit, minutes // 2)):
        # cash[t] is the previous cap's best flat result strictly before t.
        # Prefix maxima keep the best funded entry separately for each stock.
        held = cash[:-2] - buys[:, :-1]
        np.maximum.accumulate(held, axis=1, out=held)
        # A sale at t+1 can use entries through t. Only after selling may
        # we pool across symbols and carry forward the option to stay flat.
        held += sales[:, 1:]
        np.maximum(cash[2:], held.max(axis=0), out=cash[2:])
        np.maximum.accumulate(cash, out=cash)
        curve.append(int(cash[-1]) / _USD)
    curve.extend([curve[-1]] * (limit + 1 - len(curve)))
    return tuple(curve)


def _gaps(missing: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Cumulative gaps strictly before each minute, including the closing edge."""
    counts = np.zeros((len(missing), MINUTES + 1), dtype=np.int64)
    np.cumsum(missing, axis=1, out=counts[:, 1:])
    return counts


def scheduled_curve(
    day: NDArray[np.float64], *, fee_bps: int = FEE
) -> tuple[float, ...]:
    """Best observed net USD with the tested decision clock and both exits.

    Require S=1–15 symbols by T=390 minutes by five OHLCV columns, float64,
    positive or missing (NaN). Fill prices must obey the best_curve grid.
    Each eligible minute may skip, or choose a stock and hold for 5 or 15
    minutes after buying at the next open. Ignore entry signals, settlement
    and loss limits. Only a minute strictly after sale can start another trip.
    No mutation or I/O. Raise ValueError on invalid shapes, prices or fees.
    With H horizons and K=45 trips, time O(H T (S + K)), space O(T (S + H + K)).
    """
    if (
        type(day) is not np.ndarray
        or day.dtype != np.float64
        or day.ndim != 3
        or day.shape[1:] != (MINUTES, 5)
        or not 1 <= len(day) <= 15
        or np.isinf(day).any()
        or (day <= 0).any()
    ):
        raise ValueError("Expected 1–15 stocks by 390 minutes of positive OHLCV or NaN")
    buys, sales = _legs(day[:, :, 0], fee_bps)
    times = np.arange(FIRST, FIRST + COUNT)
    bars = _gaps(np.isnan(day).any(axis=2))
    eligible = (bars[:, times] == bars[:, times - FIRST]) & (
        day[:, times - 1, 3] <= ENTRY_CAP
    )
    lows = _gaps(np.isnan(day[:, :, 2]))
    entry = times + 1
    gains = []
    for hold in HORIZONS:
        sale = entry + hold
        valid = eligible & (lows[:, sale] == lows[:, entry])
        # For identical intervals only the largest contribution can improve
        # the result. The zero floor always allows a skipped transaction.
        change = sales[:, sale] - buys[:, entry]
        gains.append(np.max(change, axis=0, where=valid, initial=0))

    best = np.zeros((MINUTES + 1, MAX_TRIPS + 1), dtype=np.int64)
    for i in range(COUNT - 1, -1, -1):
        t = FIRST + i
        best[t] = best[t + 1]
        for hold, reward in zip(HORIZONS, gains, strict=True):
            take = reward[i] + best[t + hold + 2, :-1]
            np.maximum(best[t, 1:], take, out=best[t, 1:])
    return tuple(int(amount) / _USD for amount in best[FIRST])


def _daily_units(curve: tuple[float, ...]) -> list[int]:
    """Recover exact units from either canonical daily hindsight curve."""
    units: list[int] = []
    for cap, value in enumerate(curve):
        if (
            type(value) not in (float, int, np.float64)
            or not 0 <= value <= cap * _PRICE_CAP
        ):
            raise ValueError("Invalid net USD for the daily trip cap")
        # Below $4,500 the largest binary64 spacing is 2**-40 dollars,
        # less than one fee unit. Avoid a second rounding in value * 10**12.
        numerator, denominator = value.as_integer_ratio()
        amount = (numerator * _USD + denominator // 2) // denominator
        if amount / _USD != value or (units and amount < units[-1]):
            raise ValueError("Expected nondecreasing daily results in exact fee units")
        units.append(amount)
    return units


def block_curve(curves: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    """Maximize net USD across 1–5 sessions under one shared round-trip cap.

    Supply equal-length best_curve results, each including zero through K
    trips (K <= 45). Only flat daily results combine, so no share is held
    overnight. Max-plus convolution considers every split of the budget
    between the latest day and all earlier days. An assigned trip may go
    unused. Invalid shapes or amounts raise ValueError. No mutation or I/O.
    For D days, time O(D (K + 1)^2), additional space O(K + 1).
    """
    if type(curves) is not tuple or not 1 <= len(curves) <= 5:
        raise ValueError("Expected one through five daily curves")
    if any(type(day) is not tuple for day in curves):
        raise ValueError("Each daily curve must be a tuple")
    width = len(curves[0])
    if not 1 <= width <= MAX_TRIPS + 1 or any(len(day) != width for day in curves):
        raise ValueError("Expected equal-length daily curves for at most 45 trips")
    best = [0] * width
    for day in curves:
        daily = _daily_units(day)
        best = [max(best[k - i] + daily[i] for i in range(k + 1)) for k in range(width)]
    return tuple(amount / _USD for amount in best)
