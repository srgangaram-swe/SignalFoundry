"""Draw a support and a resistance line with a linear support vector machine.

Swing highs are one class and swing lows the other. The machine finds the straight strip
that separates them with the widest gap. Its lower edge is support and its upper edge is
resistance, so both lines share one slope and no point has to be picked by eye.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
SIDE: Final = 3  # A swing is the extreme of the three days on each side of it.
LEAST: Final = 3  # Fewer swings than this on either side give no lines.
STEPS: Final = 100_000
MOST_POINTS: Final = 1000  # The solver keeps one number for each pair of points.
FURTHEST: Final = 1e6  # Points are expected on a scale near one.


class SupportError(ValueError):
    """The prices cannot be used, or the lines could not be solved."""


@dataclass(frozen=True, slots=True)
class Lines:
    """Two parallel lines in log price. ``day`` counts from the first row."""

    support: float  # At day zero.
    resistance: float
    slope: float

    def at(self, day: int) -> tuple[float, float]:
        """Return the two prices on one day."""
        if not isinstance(day, (int, np.integer)) or isinstance(day, bool) or day < 0:
            raise SupportError("A day is a nonnegative row number")
        rise = self.slope * int(day)
        bottom, top = self.support + rise, self.resistance + rise
        if not -700 < bottom <= top < 700:
            raise SupportError("The lines run beyond any price by that day")
        return float(np.exp(bottom)), float(np.exp(top))


def separate(points: Array, high: NDArray[np.bool_]) -> tuple[Array, float]:
    """Return the weights and the offset of the widest strip between two classes.

    Points may lie inside the strip at a cost of one each, scaled so that both classes
    count the same. Solved by moving the two worst multipliers at a time, then proved
    by comparing the answer with the limit that no solution can beat.
    """
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or high.shape != (len(points),)
        or high.dtype != np.bool_
    ):
        raise SupportError("Each point needs two numbers and one yes or no")
    count = len(points)
    if count > MOST_POINTS or not np.abs(points).max(initial=0) <= FURTHEST:
        raise SupportError(f"Expected at most {MOST_POINTS} points on a scale near one")
    if high.all() or not high.any():
        raise SupportError("Two classes are needed")
    y = np.where(high, 1.0, -1.0)
    most = np.where(high, count / (2 * high.sum()), count / (2 * (~high).sum()))
    kernel = points @ points.T
    a, slope = np.zeros(count), np.ones(count)  # slope is 1 - y * (K (a * y)).
    for _ in range(STEPS):
        pull = y * slope
        up = np.where(high, a < most, a > 0)
        down = np.where(high, a > 0, a < most)
        i = int(np.argmax(np.where(up, pull, -np.inf)))
        j = int(np.argmin(np.where(down, pull, np.inf)))
        gap = pull[i] - pull[j]
        if gap < 1e-10:
            break
        bend = max(kernel[i, i] + kernel[j, j] - 2 * kernel[i, j], 1e-12)
        room_i = most[i] - a[i] if high[i] else a[i]
        room_j = a[j] if high[j] else most[j] - a[j]
        step = min(gap / bend, room_i, room_j)
        a[i] = most[i] if step == room_i and high[i] else a[i] + y[i] * step
        a[j] = most[j] if step == room_j and not high[j] else a[j] - y[j] * step
        a[i], a[j] = max(a[i], 0.0), max(a[j], 0.0)
        slope -= y * (kernel[:, i] - kernel[:, j]) * step
    weights = points.T @ (a * y)
    score = points @ weights
    pull = y - score
    up = np.where(high, a < most, a > 0)
    down = np.where(high, a > 0, a < most)
    offset = float(pull[up].max() + pull[down].min()) / 2
    size = float(weights @ weights)
    outside = np.maximum(0, 1 - y * (score + offset))
    found, limit = size / 2 + float(most @ outside), float(a.sum()) - size / 2
    if abs(float(a @ y)) > 1e-9 * count or found - limit > 1e-6 * max(1.0, found):
        raise SupportError("The lines could not be solved to the required precision")
    return weights, offset


def swings(high: Array, low: Array, side: int = SIDE) -> tuple[list[int], list[int]]:
    """Return the rows of the swing highs and lows that the given days already prove.

    The last ``side`` days cannot be a swing yet. The days after them are unknown.
    """
    if type(side) is not int or side < 1:
        raise SupportError("A swing needs at least one day on each side")
    if high.shape != low.shape or high.ndim != 1:
        raise SupportError("Highs and lows need the same days")
    if len(high) > MOST_POINTS // 2:
        raise SupportError(f"Use at most {MOST_POINTS // 2} days")
    both = np.concatenate([high, low])
    if not np.isfinite(both).all() or (both <= 0).any() or (high < low).any():
        raise SupportError("Each high must be a price at or above its low")
    days = range(side, len(high) - side)
    return (
        [d for d in days if high[d] >= high[d - side : d + side + 1].max()],
        [d for d in days if low[d] <= low[d - side : d + side + 1].min()],
    )


def lines(high: Array, low: Array) -> Lines | None:
    """Fit both lines to daily highs and lows, oldest first. None without swings."""
    tops, bottoms = swings(high, low)
    if len(tops) < LEAST or len(bottoms) < LEAST:
        return None
    day = np.array(tops + bottoms, dtype=np.float64)
    price = np.log(np.concatenate([high[tops], low[bottoms]]))
    points = np.column_stack([day, price])
    middle, size = points.mean(0), points.std(0)
    if not (size > 0).all():
        return None
    is_top = np.arange(len(day)) < len(tops)
    (across, upward), offset = separate((points - middle) / size, is_top)
    if upward <= 1e-9:
        return None  # The highs are not above the lows, so no strip divides them.
    slope = float(-across / upward * size[1] / size[0])
    support, resistance = (
        float(middle[1] + (edge - offset) / upward * size[1] - slope * middle[0])
        for edge in (-1, 1)
    )
    return Lines(support, resistance, slope)
