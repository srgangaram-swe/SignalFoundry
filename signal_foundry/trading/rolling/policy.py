"""Batch tabular Q-learning for a single price-taking share, long or flat.

The learning reward is measured in basis points of the opening price.
Reported P&L always comes from the separate, constrained Decimal ledger.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.rolling.grid import BPS, Array, Inputs, Sample

SWEEPS = 16
DISCOUNT = 0.9
STATES = 27
Ints = NDArray[np.int64]


def _direction(value: float) -> int:
    return int(value > 1) - int(value < -1) + 1


def state(x: Inputs, peers: bool) -> int:
    """Ternary bins for trend, mean gap and inferred common movement."""
    common = _direction(x.relation.move) if peers else 1
    return 9 * _direction(x.own[1]) + 3 * _direction(x.own[4]) + common


@dataclass(frozen=True)
class Policy:
    values: Array
    peers: bool
    last_delta: float

    def long(self, x: Inputs, held: bool, terminal: bool) -> bool:
        """Unseen states and exact ties choose cash. At close use one step."""
        q = self.values[state(x, self.peers), int(held), int(terminal)]
        return bool(q[1] > q[0])


def learn(rows: Sequence[Sample], peers: bool, fee: int) -> Policy:
    """One empirical Bellman backup per sweep, both actions per transition.

    A state includes the previous inventory. Price moves are assumed
    independent of one share. Discontinuous and last transitions liquidate.
    A second table estimates immediate rewards with a compulsory close.
    """
    n = len(rows)
    ids: Ints = np.array([state(row.features, peers) for row in rows])
    following = np.roll(ids, -1)
    returns = np.array([row.target for row in rows])
    terminal = np.array(
        [
            i + 1 == n or row.exit_at != rows[i + 1].features.at
            for i, row in enumerate(rows)
        ]
    )
    counts = np.bincount(ids, minlength=STATES).clip(min=1)
    q = np.zeros((STATES, 2, 2, 2))
    delta = 0.0
    for _ in range(SWEEPS):
        update = np.zeros_like(q)
        for action in (0, 1):
            expire = fee * action * (1 + returns / BPS)
            continuation = DISCOUNT * q[following, action, 0, :].max(axis=1)
            value = action * returns + np.where(terminal, -expire, continuation)
            immediate = action * returns - expire
            for held in (0, 1):
                change = fee * abs(action - held)
                for head, outcomes in enumerate((value, immediate)):
                    update[:, held, head, action] = (
                        np.bincount(ids, weights=outcomes - change, minlength=STATES)
                        / counts
                    )
        delta = float(np.max(np.abs(q - update)))
        q = update
    return Policy(q, peers, delta)
