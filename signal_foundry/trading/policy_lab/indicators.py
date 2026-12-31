"""First-hour indicators for the offline comparison. All times are New York time.

Reset indicators at 09:30. Only complete regular minutes are inputs. Each row
is one stock. No smoothing step sees a value after 10:29. Arithmetic and
storage are linear in the supplied bars, bounded at 15 stocks by 60 minutes.
"""

from __future__ import annotations

import numpy as np

from signal_foundry.trading.policy_lab.features import BP, cross_section
from signal_foundry.trading.policy_lab.opening_contract import HOUR
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import LOOKBACK

EXTRA = 7
PERIOD = 14


def smooth(series: Array, size: int, alpha: float) -> Array:
    """Simple-mean seed followed by exponential updates along the minute axis."""
    if series.ndim != 2 or not 1 <= size <= series.shape[1] or not 0 < alpha <= 1:
        raise ValueError("Invalid indicator warmup")
    # Center around the first observation so that a flat series stays flat.
    result = np.empty((len(series), series.shape[1] - size + 1))
    first = series[:, 0]
    result[:, 0] = first + (series[:, :size] - first[:, None]).mean(axis=1)
    for i in range(1, result.shape[1]):
        prev = result[:, i - 1]
        result[:, i] = prev + alpha * (series[:, i + size - 1] - prev)
    return result


def wilder(series: Array) -> Array:
    return smooth(series, PERIOD, 1 / PERIOD)[:, -1]


def indicators(hour: Array) -> Array:
    """Append seven indicators, one column per quantity. All bars must be usable.

    RSI uses 59 adjacent changes. True range needs an observed previous close.
    MACD and its histogram are in basis points of the last close, as is ATR.
    The VWAP proxy weights each bar's typical price by the recorded volume.
    """
    if (
        hour.ndim != 3
        or hour.shape[1:] != (HOUR, 5)
        or not np.isfinite(hour).all()
        or (hour <= 0).any()
    ):
        raise ValueError("Expected one complete positive first hour per stock")
    opening, high, low, close, volume = hour.transpose(2, 0, 1)
    last = close[:, -1]
    changes = np.diff(close, axis=1)
    up = wilder(np.maximum(changes, 0))
    down = wilder(np.maximum(-changes, 0))
    rsi = (
        np.divide(up, up + down, out=np.full_like(up, 0.5), where=(up + down) > 0) * 100
    )
    fast = smooth(close, 12, 2 / 13)
    slow = smooth(close, 26, 2 / 27)
    macd = fast[:, -slow.shape[1] :] - slow
    signal = smooth(macd, 9, 2 / 10)[:, -1]
    tr = np.maximum(high[:, 1:], close[:, :-1]) - np.minimum(low[:, 1:], close[:, :-1])
    # Compute the difference directly so an unchanged price casts no vote.
    p = last[:, None]
    above = ((p - high) + (p - low) + (p - close)) * volume
    gap = above.sum(1) / ((high + low + close) * volume).sum(1)
    return np.column_stack(
        (
            rsi,
            BP * macd[:, -1] / last,
            BP * (macd[:, -1] - signal) / last,
            BP * gap,
            BP * wilder(tr) / last,
            BP * (last / opening[:, 0] - 1),
            volume[:, -10:].sum(axis=1) / volume.sum(axis=1),
        )
    )


def relative_volume(prior: Array, current: Array) -> Array:
    """Compare with the other fourteen first hours. Fewer than ten is unknown."""
    if prior.shape != (PERIOD, len(current), HOUR, 5) or current.shape != (
        len(current),
        HOUR,
        5,
    ):
        raise ValueError("Invalid relative volume history")
    good = np.isfinite(prior).all((2, 3))
    counts = good.sum(axis=0)
    historic = np.where(good, prior[:, :, :, 4].sum(axis=2), 0.0).sum(axis=0)
    available = (counts >= 10) & (historic > 0) & np.isfinite(current).all((1, 2))
    ratios: Array = np.full(len(current), np.nan)
    np.divide(
        current[:, :, 4].sum(axis=1) * counts,
        historic,
        out=ratios,
        where=available,
    )
    return ratios


def features(hour: Array) -> Array:
    """Append to the common input set. Missing first-hour bars exclude a peer."""
    complete = np.isfinite(hour).all((1, 2))
    baseline = hour[:, -LOOKBACK:].copy()
    baseline[~complete] = np.nan
    x, _ = cross_section(baseline, HOUR)
    extra = np.full((len(hour), EXTRA), np.nan)
    extra[complete] = indicators(hour[complete])
    return np.column_stack((x, extra))
