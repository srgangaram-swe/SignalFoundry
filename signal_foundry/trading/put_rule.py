"""Sell one-week puts on a coin while it is rising. A rule only: no orders, no network.

After Friday's close, if the coin closed above its close 28 days earlier, sell a put
that expires next Friday and back it in full with cash. Otherwise hold cash. The
seller keeps the premium and pays the difference if the coin settles under the strike.

The rule is unproven. Its settings are the ones written down before the test in
docs/put-selling.md, so changing any of them needs a new test.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from statistics import NormalDist
from typing import Final

TREND_DAYS: Final = 28
DELTA: Final = 0.25
DELIVERY: Final = time(8, tzinfo=UTC)  # Listed options expire at 08:00 UTC.
FRIDAY: Final = 4
SALE_FEE: Final = 0.0003  # Of the coin's price.
DELIVERY_FEE: Final = 0.00015
FEE_CAP: Final = 0.125  # Of the option's own value.
YEAR: Final = 365 * 86400.0
_NORMAL: Final = NormalDist()
_ROOT: Final = math.sqrt(2)


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number")


@dataclass(frozen=True, slots=True)
class Put:
    """One listed contract. ``name`` is the venue's own.

    ``created`` is when it was listed, if that is known.
    """

    name: str
    strike: float
    expiry: datetime
    created: datetime | None = None

    def __post_init__(self) -> None:
        _positive(strike=self.strike)
        if self.expiry.utcoffset() != timedelta(0):
            raise ValueError("The expiry must be in UTC")


def rising(closes: Sequence[float]) -> bool:
    """Say whether the last close is above the one 28 days before it."""
    if len(closes) != TREND_DAYS + 1:
        raise ValueError(f"Expected {TREND_DAYS + 1} daily closes, oldest first")
    for close in closes:
        _positive(close=close)
    return closes[-1] > closes[0]


def expiry_after(friday: date) -> datetime:
    """Return the delivery time one week after a Friday."""
    if friday.weekday() != FRIDAY:
        raise ValueError("The rule decides after a Friday's close")
    return datetime.combine(friday + timedelta(days=7), DELIVERY)


def years(start: datetime, expiry: datetime) -> float:
    return max(0.0, (expiry - start).total_seconds() / YEAR)


def value(spot: float, strike: float, time_left: float, volatility: float) -> float:
    """Return the Black-Scholes value of a put, in dollars, at a zero interest rate."""
    _positive(spot=spot, strike=strike, volatility=volatility)
    if not math.isfinite(time_left):
        raise ValueError("time_left must be a number")
    if time_left <= 0:
        return max(strike - spot, 0.0)
    swing = volatility * math.sqrt(time_left)
    d1 = math.log(spot / strike) / swing + swing / 2
    # erfc loses less in the far tails than cdf, where the result could go under zero.
    found = strike * math.erfc((d1 - swing) / _ROOT) - spot * math.erfc(d1 / _ROOT)
    return max(0.0, strike - spot, found / 2)


def strike_for(
    spot: float, time_left: float, volatility: float, delta: float = DELTA
) -> float:
    """Return the strike whose put has this delta, without its minus sign."""
    _positive(spot=spot, time_left=time_left, volatility=volatility)
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    swing = volatility * math.sqrt(time_left)
    return spot * math.exp(swing * swing / 2 - swing * _NORMAL.inv_cdf(1 - delta))


def choose(
    puts: Iterable[Put], expiry: datetime, goal: float, spot: float
) -> Put | None:
    """Return the listed put nearest to the wanted strike, or None if none fits.

    Distance is measured in logs and a tie takes the lower strike. A put at or above
    the coin's price is never sold, however few strikes are listed.
    """
    _positive(goal=goal, spot=spot)
    fits = [put for put in puts if put.expiry == expiry and put.strike < spot]
    return min(
        fits,
        key=lambda put: (
            round(abs(math.log(put.strike / goal)), 12),
            put.strike,
            put.name,
        ),
        default=None,
    )


def sale_fee(spot: float, premium: float) -> float:
    return min(SALE_FEE * spot, FEE_CAP * premium)


def delivery_fee(settled: float, owed: float) -> float:
    return min(DELIVERY_FEE * settled, FEE_CAP * owed)


@dataclass(frozen=True, slots=True)
class Sale:
    """A put that was sold. Dollar amounts are for one coin's worth of option."""

    put: Put
    sold: datetime
    spot: float
    premium: float
    quantity: float

    def __post_init__(self) -> None:
        _positive(spot=self.spot, premium=self.premium, quantity=self.quantity)
        if not self.sold < self.put.expiry:
            raise ValueError("A put must be sold before it expires")
        if self.premium >= self.put.strike:
            raise ValueError("A put cannot be worth more than its strike")

    @property
    def income(self) -> float:
        """Premium received after the fee."""
        fee = sale_fee(self.spot, self.premium)
        return self.quantity * (self.premium - fee)

    def cost(self, settled: float) -> float:
        """What the seller pays at delivery, with the fee."""
        _positive(settled=settled)
        owed = max(self.put.strike - settled, 0.0)
        return self.quantity * (owed + delivery_fee(settled, owed))


def sell(
    put: Put, sold: datetime, spot: float, premium: float, cash: float, lot: float = 0
) -> Sale | None:
    """Sell as many as cash covers in full. None if it does not cover any.

    A ``lot`` is the smallest step the venue trades. Without one, any fraction goes.
    """
    if not (math.isfinite(cash) and math.isfinite(lot) and lot >= 0):
        raise ValueError("cash must be a number and a lot cannot be negative")
    quantity = cash / put.strike
    if lot and cash > 0:
        # Count in the numbers as written. A rounded quotient can lose a whole lot.
        step = Decimal(str(lot))
        each = Decimal(str(put.strike)) * step
        quantity = float(Decimal(str(cash)) // each * step)
    if quantity <= 0:
        return None
    return Sale(put, sold, spot, premium, quantity)
