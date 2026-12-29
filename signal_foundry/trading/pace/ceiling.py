"""Perfect-hindsight opportunity on observed minute opens for offline review.

The calculation knows future prices, allows sale proceeds to be reused from
the next minute, and ignores settlement, intratrade risk and signal delay.
Missing observations cannot supply fills. A curve for an incomplete session
describes only the available opens. These aggregates cannot issue orders.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_MAX_TRIPS = 45
_PRICE_CAP = 100
_PRICE_SCALE = 100_000_000
_BPS = 10_000
_USD = _PRICE_SCALE * _BPS
# One impossible leg dominates even 45 maximum gains. All intermediate
# amounts lie within +/- 2 * 4,600 * 10**12 units, safely inside int64.
_PENALTY = (_MAX_TRIPS + 1) * _PRICE_CAP * _USD


def _legs(
    opens: NDArray[np.float64], fee_bps: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Validate the grid and price both legs in trillionths of a dollar."""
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
    opens: NDArray[np.float64], limit: int = 45, *, fee_bps: int = 10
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
    if type(limit) is not int or not 0 <= limit <= _MAX_TRIPS:
        raise ValueError("Expected a round-trip limit from 0 through 45")
    if type(fee_bps) is not int or not 0 <= fee_bps < _BPS:
        raise ValueError("Expected an integer fee from 0 through 9,999 basis points")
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


def _daily_units(curve: tuple[float, ...]) -> list[int]:
    """Recover exact fee units from canonical float outputs of best_curve."""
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
    if not 1 <= width <= _MAX_TRIPS + 1 or any(len(day) != width for day in curves):
        raise ValueError("Expected equal-length daily curves for at most 45 trips")
    best = [0] * width
    for day in curves:
        daily = _daily_units(day)
        best = [max(best[k - i] + daily[i] for i in range(k + 1)) for k in range(width)]
    return tuple(amount / _USD for amount in best)
