"""Replay weekly put sales on past prices and measure the result.

One contract follows another. Each is held until its own delivery, so a premium can
only be earned together with the loss that belongs to it. The caller supplies what was
known at each moment and decides where the prices come from.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from statistics import fmean

from signal_foundry.trading.put_rule import Put, sell


@dataclass(frozen=True, slots=True)
class Offer:
    """One week. ``put`` is None when the rule stays in cash or nobody bought."""

    put: Put | None
    sold: datetime
    spot: float
    premium: float
    settled: float
    # The put's value at each daily close until delivery, for one coin. None means that
    # it was not sold yet.
    marks: tuple[float | None, ...]


@dataclass(frozen=True, slots=True)
class Replay:
    weekly: tuple[float, ...]
    daily: tuple[float, ...]
    sales: int
    paid_out: int  # Sales that settled under their strike.

    def __post_init__(self) -> None:
        if not self.weekly:
            raise ValueError("Nothing was replayed")


def replay(offers: Sequence[Offer]) -> Replay:
    """Start with one dollar and carry every sale to its own delivery.

    ``daily`` chains the marks and ends each week at delivery. A loss larger than the
    account cannot occur: the strike is covered and a coin cannot settle under zero.
    """
    cash, weekly, daily = 1.0, [], []
    sales = paid_out = 0
    before: datetime | None = None
    for offer in offers:
        if before is not None and offer.sold < before:
            raise ValueError("A put was sold before the one before it expired")
        start = last = cash
        sale = None
        if offer.put is not None:
            sale = sell(offer.put, offer.sold, offer.spot, offer.premium, cash)
        if sale is not None:
            before = sale.put.expiry
            held = cash + sale.income
            for mark in offer.marks:
                if mark is not None and not 0 <= mark <= sale.put.strike:
                    raise ValueError("A put is worth from zero to its strike")
                now = last if mark is None else held - sale.quantity * mark
                daily.append(now / last - 1)
                last = now
            cash = held - sale.cost(offer.settled)
            sales += 1
            paid_out += offer.settled < sale.put.strike
        else:
            before = offer.sold
            daily.extend(0.0 for _ in offer.marks)
        daily.append(cash / last - 1)
        weekly.append(cash / start - 1)
    return Replay(tuple(weekly), tuple(daily), sales, paid_out)


def growth(returns: Sequence[float], periods: float) -> float:
    """Return the compound yearly return. ``periods`` is how many make a year."""
    total = math.prod(1 + x for x in returns)
    return float(total ** (periods / len(returns)) - 1) if total > 0 else -1.0


def sortino(returns: Sequence[float], periods: float) -> float | None:
    """Return mean over downside deviation, yearly. None if nothing was ever lost."""
    down = math.sqrt(fmean(min(x, 0.0) ** 2 for x in returns))
    return fmean(returns) / down * math.sqrt(periods) if down > 0 else None


def drawdown(returns: Sequence[float]) -> float:
    """Return the largest fall from a high point, as a number from -1 to 0."""
    level = high = 1.0
    worst = 0.0
    for x in returns:
        level *= 1 + x
        high = max(high, level)
        worst = min(worst, level / high - 1)
    return worst
