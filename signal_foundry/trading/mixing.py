"""Split one account between several strategies and replay the result.

Every weight comes from returns that were over when the money moved. Two of the four
schemes optimize the ratio of average return to risk or minimize variance. Each
optimizer checks the result against a bound over all feasible portfolios.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import product
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Scheme = Literal["equal", "calm", "best_ratio", "lowest_variance"]
SCHEMES: Final[tuple[Scheme, ...]] = ("equal", "calm", "best_ratio", "lowest_variance")
MOST_PARTS: Final = 8  # The exact solution tries 3 to the power of this many cases.
CALM_DAYS: Final = 60
YEAR: Final = 365
TINY: Final = 1e-12
MAX_GAIN: Final = 1e6  # Daily simple return. Reject bad units before squaring.


class MixError(ValueError):
    """The returns or the limits cannot give a meaningful mix."""


def _highest(gain: Array, cap: float) -> float:
    """Return the highest gain.v for weights v from zero to cap that sum to one."""
    room = np.clip(1 - cap * np.arange(len(gain)), 0, cap)
    return float(room @ np.sort(gain)[::-1])


def _cases(parts: int) -> Iterator[tuple[list[int], list[int]]]:
    """Every choice of free weights and weights at the cap. The others are zero."""
    for kind in product((0, 1, 2), repeat=parts):
        free = [n for n in range(parts) if kind[n] == 1]
        if free:
            yield free, [n for n in range(parts) if kind[n] == 2]


def _room(parts: int, cap: float) -> None:
    """Refuse a cap that no set of weights can meet. It is never raised silently."""
    if isinstance(cap, (bool, np.bool_)) or not 1 / parts <= cap <= 1:
        raise MixError("The cap must leave room for weights that sum to one")


def _checked(covariance: Array, cap: float) -> Array:
    """Scale the covariance so that its largest eigenvalue is one."""
    if covariance.ndim != 2:
        raise MixError("The covariance must be a square matrix")
    parts = len(covariance)
    if not 1 <= parts <= MOST_PARTS:
        raise MixError(f"A mix needs 1 to {MOST_PARTS} parts")
    if covariance.shape != (parts, parts) or not np.isfinite(covariance).all():
        raise MixError("The covariance must be square and finite")
    _room(parts, cap)
    magnitude = float(np.abs(covariance).max())
    if magnitude == 0:
        raise MixError("The covariance must be positive definite")
    scaled = covariance / magnitude
    if not np.allclose(scaled, scaled.T, rtol=1e-9, atol=0):
        raise MixError("The covariance must be symmetric")
    scaled = (scaled + scaled.T) / 2
    values = np.linalg.eigvalsh(scaled)
    if values[0] <= TINY * values[-1]:
        raise MixError("The covariance must be positive definite")
    return np.asarray(scaled / values[-1], dtype=np.float64)


def _proved(gap: float, scale: float) -> None:
    """Refuse an answer that some allowed mix would beat."""
    if not np.isfinite([gap, scale]).all() or gap > 1e-8 * scale:
        raise MixError("The mix could not be solved to the required precision")


def lowest_variance(covariance: Array, cap: float) -> Array:
    """Return the weights from zero to ``cap``, summing to one, with the least risk."""
    s = _checked(covariance, cap)
    best, low = np.zeros(len(s)), np.inf
    for free, full in _cases(len(s)):
        left = 1 - cap * len(full)
        if left < 0:
            continue
        pull = cap * s[np.ix_(free, full)].sum(1)
        sides = np.column_stack([np.ones(len(free)), pull])
        alone, pushed = np.linalg.solve(s[np.ix_(free, free)], sides).T
        w = np.zeros(len(s))
        w[full] = cap
        w[free] = alone * (left + pushed.sum()) / alone.sum() - pushed
        risk = float(w @ s @ w)
        if w.min() >= -TINY and w.max() <= cap + TINY and risk < low:
            best, low = np.clip(w, 0, cap), risk
    _proved(_highest(-s @ best, cap) + low, low)
    return best


def best_ratio(average: Array, covariance: Array, cap: float) -> Array:
    """Return the allowed weights with the best ratio of average to risk.

    All zero, which is cash, when no allowed mix has a positive average. A gain under a
    billionth of the largest average counts as none. For a multiple
    y of the weights the problem is to raise average.y - y.S.y / 2 as far as possible
    while no part is under zero or over ``cap`` times the sum. That has one answer.
    """
    s, size = _checked(covariance, cap), float(np.abs(average).max(initial=0))
    if average.shape != (len(s),) or not np.isfinite(average).all():
        raise MixError("Each part needs one finite average")
    if size == 0:
        return np.zeros(len(s))
    mu = average / size
    if _highest(mu, cap) <= 1e-9:
        return np.zeros(len(s))
    best, top = np.zeros(len(s)), 0.0
    for free, full in _cases(len(s)):
        left = 1 - cap * len(full)
        if left <= 0:
            continue
        basis = np.zeros((len(s), len(free)))
        # The first column has unit sum. All other columns move weight
        # between two free parts. This avoids dividing by a nearly empty
        # remainder when the cap is just below a reciprocal integer.
        basis[full, 0] = cap
        basis[free, 0] = left / len(free)
        basis[free[1:], range(1, len(free))] = 1
        basis[free[0], 1:] = -1
        y = basis @ np.linalg.solve(basis.T @ s @ basis, basis.T @ mu)
        total, gain = float(y.sum()), float(mu @ y - y @ s @ y / 2)
        allowed = total > 0 and y.min() >= -TINY * total
        if allowed and y.max() <= (cap + TINY) * total and gain > top:
            best, top = np.clip(y / total, 0, cap), gain
    earned = float(mu @ best)
    if earned <= 0:
        raise MixError("No positive solution met the required precision")
    _proved(_highest(mu - earned / (best @ s @ best) * s @ best, cap), earned)
    return best


def _days(returns: Array, minimum: int) -> None:
    if returns.ndim != 2 or not 1 <= returns.shape[1] <= MOST_PARTS:
        raise MixError(f"Returns need rows of days and 1 to {MOST_PARTS} strategies")
    if len(returns) < minimum:
        raise MixError(f"Expected at least {minimum} rows of returns")
    if not np.isfinite(returns).all() or returns.min(initial=0) < -1:
        raise MixError("A daily return must be finite and at least -1")
    if returns.max(initial=0) > MAX_GAIN:
        raise MixError("A daily return grew beyond the supported scale")


def shrunk(returns: Array) -> Array:
    """Halve off-diagonal sample covariances and add a small diagonal floor."""
    _days(returns, 2)
    sample = np.atleast_2d(np.cov(returns.T))
    return np.asarray(
        0.5 * sample + 0.5 * np.diag(np.diag(sample)) + TINY * np.eye(len(sample))
    )


def weigh(scheme: Scheme, past: Array, cap: float) -> Array:
    """Choose weights from past daily returns, one column for each strategy.

    With too little history every scheme gives equal shares. The cap limits Markowitz's
    two schemes only. ``calm`` may put everything into the one part that moved.
    """
    if scheme not in SCHEMES:
        raise MixError(f"Choose one of {', '.join(SCHEMES)}")
    _days(past, 0)
    parts = past.shape[1]
    _room(parts, cap)
    even = np.full(parts, 1 / parts)
    if scheme == "calm" and len(past) >= CALM_DAYS:
        recent = past[-CALM_DAYS:]
        moved = recent.max(0) > recent.min(0)  # Exact, unlike a tiny spread.
        if not moved.any():
            return even
        active = recent[:, moved]
        scale = np.abs(active).max(0)
        spread = (active / scale).std(0) * scale
        if not (spread > 0).all():
            raise MixError("Too little variation to measure portfolio risk")
        quiet = np.zeros(parts)
        quiet[moved] = spread.min() / spread
        return quiet / quiet.sum()
    if scheme in ("best_ratio", "lowest_variance") and len(past) >= YEAR:
        year = past[-YEAR:]
        if scheme == "best_ratio":
            return best_ratio(year.mean(0), shrunk(year), cap)
        return lowest_variance(shrunk(year), cap)
    return even


@dataclass(frozen=True, slots=True)
class Mix:
    """``moved`` counts each purchase and each sale as a share of the account."""

    returns: Array
    weights: tuple[tuple[int, Array], ...]  # The first row they apply to.
    moved: float


def blend(
    returns: Array,
    moves: Iterable[int],
    scheme: Scheme,
    *,
    cap: float = 0.6,
    fee: float = 0.005,
) -> Mix:
    """Run one account through the daily ``returns`` of several strategies.

    Each row in ``moves`` must be unique. Only earlier rows set the weights. Row 0
    always opens the account, free of charge. ``fee`` is paid on each purchase and sale.
    ``cap`` limits each part under Markowitz's two schemes. It is checked for all four.
    """
    _days(returns, 1)
    if isinstance(fee, (bool, np.bool_)) or not 0 <= fee < 0.5:
        raise MixError("The fee must be a share from 0 to under 0.5")
    days = set()
    for move in moves:
        if isinstance(move, bool) or not isinstance(move, int | np.integer):
            raise MixError("A move must be a row number")
        if not 0 <= move < len(returns):
            raise MixError("A move lies outside the returns")
        if move in days:
            raise MixError("Only one move per row is allowed")
        days.add(int(move))
    held, cash, moved = np.zeros(returns.shape[1]), 1.0, 0.0
    out, used = np.zeros(len(returns)), []
    for n, row in enumerate(returns):
        before = cash + float(held.sum())
        if before <= 0:
            break  # Nothing is left to trade. The remaining days stay at zero.
        if n == 0 or n in days:
            # Validate the table once. No rule needs more than one year.
            w = weigh(scheme, returns[max(0, n - YEAR) : n], cap)
            change = float(np.abs(w * before - held).sum()) if n else 0.0
            held = w * (before - fee * change)
            # Weights sum to one or are all zero. A rounding rest is not cash.
            cash = 0.0 if w.any() else before - fee * change
            moved += change / before
            used.append((n, w))
        with np.errstate(over="ignore"):
            held = held * (1 + row)
            after = cash + float(held.sum())
        if not np.isfinite(after):
            raise MixError("The account grew beyond what a number can hold")
        out[n] = after / before - 1
    return Mix(out, tuple(used), moved)
