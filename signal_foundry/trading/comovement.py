"""Measure how a group of coins moves together, from their returns alone.

Each function takes rows of days or hours and one column for each coin, oldest first.
None of them predicts anything. They describe the rows they are given, so a trading rule
must pass only the rows that were known when it decided.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
LARGEST: Final = 1e6  # A return above this is an error in the data.


class ComovementError(ValueError):
    """The returns cannot give the measure."""


def _usable(returns: Array) -> None:
    if not np.isfinite(returns).all() or np.abs(returns).max(initial=0) > LARGEST:
        raise ComovementError("A return is missing or too large")


def _table(returns: Array, rows: int) -> Array:
    if returns.ndim != 2 or len(returns) < rows or returns.shape[1] < 2:
        raise ComovementError(f"Expected at least {rows} rows and two coins")
    _usable(returns)
    if (returns.max(0) - returns.min(0) <= 1e-12 * np.abs(returns).max(0)).any():
        raise ComovementError("A coin did not move")
    if (returns.std(0) < 1e-100).any():
        raise ComovementError("A coin moved too little to measure")
    return returns


def absorbed(returns: Array, parts: int = 2) -> float:
    """Return the share of all movement that the strongest common drivers explain.

    Near one, the coins move as one and holding several spreads little risk. Each coin
    is first scaled to the same variance, so a wild one does not decide the answer.
    """
    table = _table(returns, 3)
    if type(parts) is not int or not 1 <= parts <= table.shape[1]:
        raise ComovementError("The drivers must be a whole number up to the coins")
    strength = np.linalg.eigvalsh(np.corrcoef(table.T))
    return float(strength[-parts:].sum() / strength.sum())


def turbulence(returns: Array) -> float:
    """Return how unusual the last row is next to all rows before it.

    About one on a normal day. This is the squared Mahalanobis distance per coin, with
    half of the covariance moved onto its diagonal. It rises when a move is large, and
    when coins that normally move together part ways.
    """
    if returns.ndim != 2 or len(returns) < 4:
        raise ComovementError("Turbulence needs three prior rows and one new row")
    past, last = _table(returns[:-1], 3), returns[-1]
    _usable(last)
    spread = np.cov(past.T)
    spread = 0.5 * spread + 0.5 * np.diag(np.diag(spread))
    away = last - past.mean(0)
    return float(away @ np.linalg.solve(spread, away) / len(away))


def follows(returns: Array, leader: int = 0, lag: int = 1) -> Array:
    """Return each coin's correlation with the leader's return ``lag`` rows earlier.

    Lag zero is the ordinary correlation. A value near zero at lag one means that the
    leader's last move says little about a coin's next one.
    """
    table = _table(returns, 3)
    if type(lag) is not int or type(leader) is not int:
        raise ComovementError("The coin and the lag must be whole numbers")
    if not 0 <= lag <= len(table) - 3 or not 0 <= leader < table.shape[1]:
        raise ComovementError("No such coin or too long a lag")
    first, then = table[: len(table) - lag, leader], table[lag:]
    _table(np.column_stack([first, then]), 3)
    return np.array([np.corrcoef(first, column)[0, 1] for column in then.T])
