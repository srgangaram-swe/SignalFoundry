"""Causal Fourier features for one-minute log returns.

The last axis always ends at the last completed minute. Every width uses
one-minute hops. No session joins or padding. For N stocks at T decisions
the transform costs O(N T W log W) work and O(N T W) temporary storage,
W <= 64. The time of day, the outcome and the execution path are absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.policy_lab.panel import Array

WIDTHS = (16, 32, 64)
BANDS = (1 / 16, 1 / 8, 1 / 4)
# The eight columns encode phase continuously instead of wrapping at pi.
PERIODS = (4, 8, 16, 32)
SUMMARY = 6


def transform(rows: Array) -> NDArray[np.complex128]:
    """Complex one-sided coefficients. Match Signalattice's mean and Hann choices."""
    if (
        rows.ndim != 2
        or rows.shape[1] not in WIDTHS
        or not len(rows)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Use complete windows of 16, 32 or 64 returns")
    centered = rows - rows.mean(axis=1, keepdims=True)
    near = np.max(np.abs(centered), axis=1) <= 1e-12 * np.max(np.abs(rows), axis=1)
    centered[near] = 0.0
    return np.asarray(
        np.fft.rfft(centered * np.hanning(rows.shape[1]), axis=1), dtype=np.complex128
    )


def summary(rows: Array) -> Array:
    """Four power shares, entropy in [0,1], and log(1 + total power).

    Ignore zero frequency. Only interior bins need a factor of two.
    Flat windows have zero energy and contribute no periodic direction.
    """
    n = rows.shape[1]
    power = np.abs(transform(rows)[:, 1:]) ** 2
    power[:, :-1] *= 2
    power /= n * np.square(np.hanning(n)).sum()
    total = power.sum(axis=1)
    prob = power / np.where(total > 0, total, 1)[:, None]
    groups = np.searchsorted(BANDS, np.fft.rfftfreq(n)[1:], side="right")
    shares = [prob[:, groups == k].sum(axis=1) for k in range(4)]
    entropy = -(prob * np.log(np.where(prob > 0, prob, 1))).sum(axis=1) / np.log(n // 2)
    return np.column_stack((*shares, entropy, np.log1p(total)))


def phase(rows: Array) -> Array:
    """Real and imaginary coefficients in a fixed basis, divided by total norm.

    These axes refer to the same point in each trailing 64-minute window.
    Low-amplitude components have little influence even if their phase is noisy.
    """
    if rows.ndim != 2 or rows.shape[1] != 64:
        raise ValueError("Phase needs 64 adjacent log returns")
    z = transform(rows)
    length = np.linalg.norm(z[:, 1:], axis=1)
    part = (
        z[:, [64 // period for period in PERIODS]]
        / np.where(length > 0, length, 1)[:, None]
    )
    return np.column_stack((part.real, part.imag))


@dataclass(frozen=True)
class Spectra:
    narrow: Array
    medium: Array
    wide: Array
    delta: Array
    angles: Array


def describe(rows: Array) -> Spectra:
    """Aligned STFT summaries and the change between two adjacent half hours."""
    angles = phase(rows)
    medium = summary(rows[:, -32:])
    return Spectra(
        summary(rows[:, -16:]),
        medium,
        summary(rows),
        medium - summary(rows[:, :32]),
        angles,
    )
