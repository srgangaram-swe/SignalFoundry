"""An unattainable upper comparison for a fixed one-share intraday schedule.

This diagnostic belongs after the backtest. It sees eventual sale prices
before choosing a stock and can skip any loss. Never use it as a forecast,
an investment benchmark, or a way to select a decision time.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from signal_foundry.trading.models import Limits
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import (
    ARRIVALS,
    FEE,
    HOLD,
    LAST_DELAY,
    MINUTES,
)

COST = Decimal(FEE) / 10000
LIMIT = Limits().maximum_order_notional


def ceiling(opens: Array, *, last_delay: int) -> Decimal | None:
    """Sum the largest feasible net gain in each disjoint window.

    Include even those candidates that fail the historical signal, history
    and risk checks. An unobserved candidate price leaves the bound unknown.
    Only the entry and exit opens can affect this optimistic calculation.
    """
    if (
        opens.ndim != 2
        or opens.shape[1] != MINUTES
        or not 1 <= len(opens) <= 15
        or not 0 <= last_delay <= LAST_DELAY
    ):
        raise ValueError("One session of minute opens is required")
    total = Decimal(0)
    for t in ARRIVALS:
        prices = opens[:, t : t + last_delay + 1]
        exits = opens[:, t + HOLD]
        if not np.isfinite(prices).all() or not np.isfinite(exits).all():
            return None
        if (prices <= 0).any() or (exits <= 0).any():
            raise ValueError("Invalid execution price")
        best = Decimal(0)
        for buy, sell in zip(prices.min(axis=1), exits, strict=True):
            a, b = Decimal(str(buy)), Decimal(str(sell))
            if max(a, b) <= LIMIT:
                best = max(best, b - a - COST * (a + b))
        total += best
    return total
