"""Past-only opening features and a graph-regularized conditional return model.

The rows of the graph are the direction of the median opening move. Columns
describe a stock's excess over that median. Adjacent cells share information
by penalizing squared differences. No portfolio or execution authority.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.policy_lab.opening_contract import (
    ENTRY,
    EXIT,
    HISTORY,
    OpeningFit,
)
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, HURDLE

REGULARIZER = 12.0
CELLS = 9
BP = 10000
Ints = NDArray[np.int64]


def laplacian() -> Array:
    """L has degree on the diagonal and -1 for each orthogonal neighbor."""
    indices = np.arange(CELLS)
    rows, cols = np.divmod(indices, 3)
    distance = abs(np.subtract.outer(rows, rows)) + abs(np.subtract.outer(cols, cols))
    adjacency = (distance == 1).astype(float)
    return np.asarray(np.diag(adjacency.sum(axis=1)) - adjacency, dtype=float)


@dataclass(frozen=True)
class Morning:
    indices: Ints
    cells: Ints
    price: Array


def morning(first: Array) -> Morning:
    """Assign the group at 09:35 from the five completed one-minute bars."""
    if first.ndim != 3 or first.shape[1:] != (5, 5):
        raise ValueError("Expected only the opening five minutes")
    idx = np.flatnonzero(
        np.isfinite(first).all(axis=(1, 2)) & (first[:, -1, 3] <= ENTRY_CAP)
    )
    if len(idx) < 3:
        raise ValueError("Insufficient cross-section at the open")
    price = first[idx, -1, 3]
    move = BP * (price / first[idx, 0, 0] - 1)
    market = float(np.median(move))
    row = int(np.digitize(market, [-10, 10]))
    col = np.digitize(move - market, [-25, 25])
    return Morning(
        idx.astype(np.int64), np.asarray(3 * row + col, dtype=np.int64), price
    )


def sample(data: Morning, market: Array) -> tuple[Ints, Array]:
    """Observed targets only. Missing later prices never influence morning()."""
    buy = market[data.indices, ENTRY, 0]
    sell = market[data.indices, EXIT, 0]
    good = np.isfinite(buy) & np.isfinite(sell)
    return data.cells[good], BP * (sell[good] / buy[good] - 1)


@dataclass(frozen=True)
class Conditions:
    common: float
    conditional: Array

    def choice(self, current: Morning, *, stratified: bool) -> int | None:
        estimate = self.conditional[current.cells] if stratified else self.common
        score = current.price * (estimate - HURDLE)
        best = int(np.argmax(score))
        return int(current.indices[best]) if score[best] > 0 else None

    def errors(self, labelled: tuple[Ints, Array]) -> OpeningFit:
        z, target = labelled
        if not len(target):
            raise ValueError("No observed close for evaluating the forecasts")
        return OpeningFit(
            rows=len(target),
            graph=float(np.mean(abs(self.conditional[z] - target))),
            common=float(np.mean(abs(self.common - target))),
            zero=float(np.mean(abs(target))),
        )


def smooth(cells: Ints, target: Array) -> Conditions:
    """Solve the 9x9 positive definite normal equations. Clip training only.

    With n examples, O(n log n + 9^3) time including the quantile calculation,
    O(n + 9^2) extra space. Shrinking toward the common mean makes every
    diagonal strictly dominant even when a cell has no observations.
    """
    if (
        target.ndim != 1
        or cells.shape != target.shape
        or not 30 <= len(target) <= 300
        or not np.isfinite(target).all()
        or (cells < 0).any()
        or (cells >= CELLS).any()
    ):
        raise ValueError("Invalid opening training rows")
    bounded = np.clip(target, *np.quantile(target, [0.01, 0.99]))
    mean = float(bounded.mean())
    n = np.bincount(cells, minlength=CELLS)
    lhs = np.diag(n + REGULARIZER) + REGULARIZER * laplacian()
    rhs = np.bincount(cells, weights=bounded, minlength=CELLS) + REGULARIZER * mean
    fitted = np.linalg.solve(lhs, rhs)
    if not np.isfinite(fitted).all() or not np.allclose(
        lhs @ fitted, rhs, rtol=1e-9, atol=1e-8
    ):
        raise ValueError("Unstable opening estimates")
    return Conditions(mean, fitted)


def train(prior: Array) -> tuple[Conditions, OpeningFit]:
    """One rolling fit per test date, using only settled prior sessions."""
    if len(prior) != HISTORY:
        raise ValueError("Twenty prior sessions required")
    examples = [sample(morning(day[:, :5]), day) for day in prior]
    cells = np.concatenate([c for c, y in examples])
    outcomes = np.concatenate([y for c, y in examples])
    model = smooth(cells, outcomes)
    return model, model.errors((cells, outcomes))
