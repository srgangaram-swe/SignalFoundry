"""One feature row per observed decision and affordable stock.

Encode the price peer group before assigning future labels. Compressed rows
avoid marking a missing history as a valid zero. A session contributes at
most 300 × 15 opportunities and exactly two potential exit horizons per row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signal_foundry.trading.pace.schedule import COUNT, FIRST, HORIZONS, INTERVAL
from signal_foundry.trading.pace.spectrum import describe
from signal_foundry.trading.policy_lab.features import BP, cross_section
from signal_foundry.trading.policy_lab.indicators import indicators
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, HURDLE, MINUTES

Index = NDArray[np.int64]
Flags = NDArray[np.bool_]


@dataclass(frozen=True)
class Rows:
    minute: Index
    stock: Index
    close: Array
    drop: Array
    bounce: Flags
    time: Array
    st16: Array
    st32: Array
    st64: Array
    delta: Array
    angles: Array

    def __len__(self) -> int:
        return len(self.minute)


def _peer(windows: Array, good: Flags, minutes: Index) -> Array:
    """Use the same 20-minute peer definitions as the slower stock study."""
    result = []
    for panel, keep, t in zip(windows, good, minutes, strict=True):
        if not keep.any():
            continue
        active = panel[:, -20:].copy()
        active[~keep] = np.nan
        data, _ = cross_section(active, int(t))
        result.append(data[keep])
    return np.vstack(result)


def observe(day: Array, *, offset: int | None = None) -> Rows:
    """Stride of five is only used to thin earlier fit dates, before fitting."""
    if (
        day.ndim != 3
        or day.shape[1:] != (MINUTES, 5)
        or not 1 <= len(day) <= 15
        or (offset is not None and not 0 <= offset < INTERVAL)
    ):
        raise ValueError("Invalid session or sampling offset")
    minutes = np.arange(FIRST, FIRST + COUNT, dtype=np.int64)
    if offset is not None:
        minutes = minutes[offset::INTERVAL]
    windows = np.lib.stride_tricks.sliding_window_view(day, FIRST, axis=1)
    panels = windows[:, minutes - FIRST].transpose(1, 0, 3, 2)
    good = np.isfinite(panels).all((2, 3)) & (panels[:, :, -1, 3] <= ENTRY_CAP)
    if not good.any():
        raise ValueError("No eligible minute history")
    t, s = np.nonzero(good)
    minute = minutes[t]
    bars = panels[good]
    close = bars[:, :, 3]
    if (bars <= 0).any():
        raise ValueError("Prices and volume must be positive")
    returns = np.diff(np.log(close), axis=1) * BP
    drop = BP * (close[:, -1] / close[:, -6] - 1)
    technical = indicators(bars[:, -60:])
    bounce = (drop < -HURDLE) & (returns[:, -1] > 0) & (technical[:, 3] < 0)
    angle = 2 * np.pi * minute / MINUTES
    time = np.column_stack(
        (
            _peer(panels, good, minutes),
            technical,
            returns.sum(axis=1),
            returns.std(axis=1),
            returns[:, -32:].sum(axis=1),
            returns[:, -32:].std(axis=1),
            returns[:, -16:].sum(axis=1),
            returns[:, -16:].std(axis=1),
            np.sin(angle),
            np.cos(angle),
        )
    )
    st = describe(returns)
    return Rows(
        minute,
        s,
        close[:, -1],
        drop,
        bounce,
        time,
        st.narrow,
        st.medium,
        st.wide,
        st.delta,
        st.angles,
    )


def labels(day: Array, rows: Rows) -> Array:
    """Future opens appear only here for fitting or scoring and in the simulator."""
    entries = rows.minute + 1
    price = day[rows.stock, entries, 0]
    return np.column_stack(
        [BP * (day[rows.stock, entries + h, 0] / price - 1) for h in HORIZONS]
    )
