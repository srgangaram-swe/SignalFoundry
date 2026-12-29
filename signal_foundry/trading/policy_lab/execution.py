"""One-share optimal stopping. Fit only on completed prior price paths.

The unavoidable purchase at minute five is the terminal boundary. Buying
now has zero incremental savings. Waiting earns the drop in fill cost to
the next minute. Undiscounted savings telescope to implementation shortfall
improvement relative to arrival. The simulated share never moves the market.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import FEE, LAST_DELAY

CLIP = 0.2
KL_LIMIT = 0.02
BUCKETS = 18
ROUNDS = 12
PASSES = 4
Ints = NDArray[np.int64]


def states(x: Array) -> Ints:
    """Ternary directions on 1 and 5 minutes, with high/low activity."""
    a = np.digitize(x[..., 2], [-0.15, 0.15])
    b = np.digitize(x[..., 3], [-0.12, 0.12])
    return np.asarray(6 * a + 2 * b + (x[..., 6] > 0), dtype=np.int64)


def rewards(prices: Array) -> Array:
    """One step in basis points of the original arrival, inclusive of buy cost."""
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("Invalid historical fill")
    return -(10000 + FEE) * np.diff(prices, axis=1) / prices[:, :1]


def learn_q(x: Array, r: Array) -> tuple[Array, int]:
    """Exact backwards fitted tabular Q backups on the historical simulator."""
    ids = states(x)
    q = np.zeros((LAST_DELAY, BUCKETS))
    future = np.zeros(len(r))
    observed = 0
    for k in range(LAST_DELAY - 1, -1, -1):
        column = ids[:, k]
        counts = np.bincount(column, minlength=BUCKETS)
        q[k] = np.bincount(
            column, weights=r[:, k] + future, minlength=BUCKETS
        ) / counts.clip(min=1)
        observed += int(np.count_nonzero(counts))
        future = q[k, column].clip(min=0)
    return q, observed


def probability(x: Array, theta: Array) -> Array:
    """Bernoulli probability of waiting for one more minute."""
    return np.asarray(1 / (1 + np.exp(-np.clip(x @ theta, -20, 20))), dtype=float)


def gradient(
    x: Array, action: Array, old: Array, new: Array, advantage: Array
) -> Array:
    """Gradient of the PPO-Clip objective, with the sign-dependent flat regions."""
    ratio = np.where(action == 1, new / old, (1 - new) / (1 - old))
    flat = ((advantage > 0) & (ratio > 1 + CLIP)) | (
        (advantage < 0) & (ratio < 1 - CLIP)
    )
    weight = np.where(flat, 0, ratio * advantage * (action - new))
    return np.asarray(x.T @ weight / len(weight), dtype=float)


def divergence(old: Array, new: Array) -> float:
    """Mean exact KL from the behavior policy to the proposed policy."""
    value = old * np.log(old / new) + (1 - old) * np.log((1 - old) / (1 - new))
    return max(0.0, float(value.mean()))


@dataclass(frozen=True)
class Rollout:
    x: Array
    wait: Array
    old: Array
    returns: Array
    gain: float


def sample(x: Array, r: Array, theta: Array, random: np.random.Generator) -> Rollout:
    """Fresh on-policy episodes. A buy masks every subsequent decision."""
    prob = probability(x, theta)
    wait = (random.random(prob.shape) < prob).astype(float)
    active = np.ones_like(wait, dtype=bool)
    active[:, 1:] = np.cumprod(wait[:, :-1], axis=1) > 0
    gains = np.where(active, wait * r, 0.0)
    returns = np.cumsum(gains[:, ::-1], axis=1)[:, ::-1]
    return Rollout(
        x[active],
        wait[active],
        prob[active],
        returns[active],
        float(returns[:, 0].mean()),
    )


@dataclass(frozen=True)
class Actor:
    theta: Array
    max_kl: float
    updates: int
    reward: float


def learn_ppo(x: Array, r: Array, seed: int) -> Actor:
    """Small logistic actor with a ridge value baseline and undiscounted returns.

    Freeze the behavior policy within each rollout. Update the critic only
    after computing advantages. Reject a step beyond the KL budget and
    resample before optimizing a different surrogate. No future test states.
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros(x.shape[2])
    critic = np.zeros_like(theta)
    largest = 0.0
    updates = 0
    for _ in range(ROUNDS):
        run = sample(x, r, theta, rng)
        advantage = run.returns - run.x @ critic
        advantage = (advantage - advantage.mean()) / max(1.0e-8, float(advantage.std()))
        critic = np.linalg.solve(
            run.x.T @ run.x + np.eye(len(theta)), run.x.T @ run.returns
        )
        for _ in range(PASSES):
            g = gradient(run.x, run.wait, run.old, probability(run.x, theta), advantage)
            if not np.isfinite(g).all():
                raise ValueError("Invalid PPO update")
            proposed = theta + 0.45 * g
            kl = divergence(run.old, probability(run.x, proposed))
            if kl > KL_LIMIT:
                break
            largest = max(largest, kl)
            theta = proposed
            updates += 1
    return Actor(theta, largest, updates, run.gain)


@dataclass(frozen=True)
class Timing:
    q: Array
    observed: int
    actor: Actor
    episodes: int

    def delays(self, x: Array) -> tuple[int, int]:
        """Apply one state at a time. On a missing signal flag the path for audit."""
        q = ppo = LAST_DELAY
        for k, obs in enumerate(x):
            if not np.isfinite(obs).all():
                break
            if q == LAST_DELAY and self.q[k, int(states(obs))] <= 0:
                q = k
            if ppo == LAST_DELAY and float(obs @ self.actor.theta) <= 0:
                ppo = k
            if q != LAST_DELAY and ppo != LAST_DELAY:
                break
        return q, ppo


def fit_timing(x: Array, prices: Array, seed: int) -> Timing:
    """O(rounds × parents × 5 × features). Keep only the current fold."""
    if (
        x.ndim != 3
        or x.shape[1:] != (LAST_DELAY, 7)
        or prices.shape != (len(x), LAST_DELAY + 1)
        or not 1 <= len(x) <= 3000
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid execution episodes")
    r = rewards(prices)
    q, n = learn_q(x, r)
    return Timing(q, n, learn_ppo(x, r, seed), len(x))
