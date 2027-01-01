"""Replay a carry trade: own a coin, short its perpetual contract, collect the funding.

Equal quantities of both cancel the price. What remains is funding, fees and the gap
between the two prices. The short still needs margin. A fast rise can use it up, and
then the margin is lost even though the coin has gained as much.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Final

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
COIN_SHARE: Final = 2 / 3
CALL: Final = 0.20  # Even out when the margin is under this share of the short.
LOST: Final = 0.05  # Under this share the venue closes the short and keeps the margin.


class CarryError(ValueError):
    """The hourly series do not belong together."""


@dataclass(frozen=True, slots=True)
class Hours:
    """Hourly rows. A price is NaN when nothing traded in that hour."""

    coin: Array  # Opening prices.
    contract: Array
    contract_high: Array  # The highest price within the hour after the opening.
    funding: Array  # The rate paid to a short at the opening. Zero when none is due.
    even_out: NDArray[np.bool_]  # Whether the two legs are set back at this opening.

    def __post_init__(self) -> None:
        columns = (self.coin, self.contract, self.contract_high, self.funding)
        if (
            len({x.shape for x in (*columns, self.even_out)}) != 1
            or self.coin.ndim != 1
        ):
            raise CarryError("Every series needs the same hours")
        if len(self.coin) < 2 or not np.isfinite([x[0] for x in columns]).all():
            raise CarryError("The first hour needs every price")
        if not np.isfinite(self.funding).all():
            raise CarryError("An hour without funding is zero, not missing")
        if self.even_out.dtype != np.bool_:
            raise CarryError("Evening out is yes or no for each hour")
        if any((x <= 0).any() or np.isinf(x).any() for x in columns[:3]):
            raise CarryError("A price must be a number above zero, or missing")
        both = np.isfinite(self.contract) & np.isfinite(self.contract_high)
        if (self.contract_high[both] < self.contract[both]).any():
            raise CarryError("The highest price is under the opening price")


@dataclass(frozen=True, slots=True)
class Carry:
    """``value`` starts from one dollar. Each opening's value uses nothing after it."""

    value: Array
    funding: float
    calls: int  # Extra trades because the margin ran low.
    lost_at: int | None  # The hour in which the margin was lost.


def replay(hours: Hours, *, coin_fee: float, contract_fee: float) -> Carry:
    """Hold 2/3 of the account in the coin against an equal quantity sold short.

    Each hour counts the price change first, then funding on what was held, then the
    margin test, then any trade. A trade needs a price in both markets, so it waits
    through an hour without one.
    """
    if not (0 <= coin_fee < 0.1 and 0 <= contract_fee < 0.1):
        raise CarryError("A fee must be a share from 0 to under 0.1")
    margin, held, paid, calls = 1.0, 0.0, 0.0, 0
    coin, contract = float(hours.coin[0]), float(hours.contract[0])
    value, lost_at = np.empty(len(hours.coin)), None
    planned = short = False  # Each waits on its own until both markets trade.
    for n in range(len(value)):
        if np.isfinite(hours.coin[n]):
            coin = float(hours.coin[n])
        if lost_at is None:
            if np.isfinite(hours.contract[n]):
                margin -= held * (float(hours.contract[n]) - contract)
                contract = float(hours.contract[n])
            received = held * contract * float(hours.funding[n])
            margin, paid = margin + received, paid + received
            # A subsequent liquidation can leave a finite spot balance even
            # if a funding transfer or the contract loss overflowed.
            if not isfinite(margin) or not isfinite(paid):
                raise CarryError("The prices or rates are too large to follow")
            if held and margin < LOST * held * contract:
                lost_at = n
        if lost_at is not None:
            if held and np.isfinite(hours.coin[n]):  # Only the coin is left. Sell it.
                margin, held = held * coin * (1 - coin_fee), 0.0
            value[n] = held * coin if held else margin
            continue
        planned = planned or bool(hours.even_out[n])
        short = short or (held > 0 and margin < CALL * held * contract)
        both = np.isfinite(hours.coin[n]) and np.isfinite(hours.contract[n])
        if (planned or short) and both:
            cost, total = (
                coin_fee * coin + contract_fee * contract,
                margin + held * coin,
            )
            # Solve want = 2/3 x (total - cost x |want - held|) / coin.
            share = COIN_SHARE / coin
            side = 1 if share * total > held else -1
            want = share * (total + side * cost * held) / (1 + side * share * cost)
            margin += (held - want) * coin - cost * abs(want - held)
            calls += not planned
            held, planned, short = want, False, False
        value[n] = margin + held * coin
        high = float(hours.contract_high[n])
        if n + 1 < len(value) and np.isfinite(high):  # The last opening ends the test.
            if margin - held * (high - contract) < LOST * held * high:
                lost_at = n  # It shows from the next opening on.
    if not np.isfinite(value).all():
        raise CarryError("The prices or rates are too large to follow")
    return Carry(value, paid, calls, lost_at)
