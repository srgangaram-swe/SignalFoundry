"""Crypto trend targets. Research code that knows nothing about orders.

Ten slots of 10% each go to last December's most traded coins. A coin is held while
its own 28-day return and Bitcoin's are both positive, and it gets less money when its
price swings more. Everything else stays in cash. A second rule holds only Bitcoin or
cash, see ``bitcoin_share``. Settings are fixed: they are the
ones tested once on held-out dates, so changing any of them needs a new test.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from statistics import fmean, pstdev
from sys import float_info

SLOTS = 10
CLOSES = 91  # Daily closes needed, oldest first, ending with the decision day.
MIN_CLOSES = 89
RETURN_DAYS = 28
SWING_DAYS = 30
MIN_SWINGS = 28
YEARLY_SWING = 0.4
AVERAGE_DAYS = 50
BITCOIN = "BTCUSDT"

# Stable, wrapped, staked, gold and foreign-money tokens do not follow this rule.
_EXCLUDED = frozenset(
    (
        "USDT USDC DAI PAX BUSD GUSD PYUSD EURC UST USTC MUSD GYEN USDS USDSB SUSD "
        "USD1 USDP RLUSD EURT EURI FDUSD TUSD USDE XUSD BFUSD USDD FRAX LUSD VAI AEUR "
        "WBTC CBBTC CBETH LSETH MSOL JITOSOL BNSOL WBETH WAMPL PAXG XAUT WSTETH RETH "
        "STETH BTC EUR GBP AUD TRY BRL RUB UAH NGN BIDR IDRT BKRW ZAR PLN RON ARS JPY "
        "MXN CZK COP"
    ).split()
)
_PAIR = re.compile(r"([A-Z0-9]{2,15})USDT")
_LEVERAGED = re.compile(r".*(UP|DOWN|BULL|BEAR)")
_NOT_LEVERAGED = frozenset(("JUP", "SUP", "SYRUP"))

Closes = Sequence[float | None]


def ordinary(pair: str) -> bool:
    """Say whether a pair is an ordinary coin priced in USDT."""
    match = _PAIR.fullmatch(pair)
    if match is None or match[1] in _EXCLUDED:
        return False
    return match[1] in _NOT_LEVERAGED or not _LEVERAGED.fullmatch(match[1])


def yearly_list(december: Mapping[str, Decimal]) -> tuple[str, ...]:
    """Rank eligible pairs by exact December turnover, breaking ties by name.

    A zero total means no trading. Invalid totals must not silently let
    another coin into the portfolio.
    """
    ranked = []
    for pair, total in december.items():
        if not ordinary(pair):
            continue
        if not isinstance(total, Decimal) or not total.is_finite() or total < 0:
            raise ValueError("Expected a finite, nonnegative Decimal turnover")
        if total:
            # Unary minus can round the amount under the caller's precision.
            ranked.append((total.copy_negate(), pair))
    if len(ranked) < SLOTS:
        raise ValueError("Fewer than ten ordinary pairs traded")
    return tuple(pair for _, pair in sorted(ranked)[:SLOTS])


def _valid_close(value: object) -> bool:
    # True compares equal to 1. Check range before converting huge integers.
    return value is None or (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value <= float_info.max
    )


def _checked(closes: Closes) -> Closes:
    if isinstance(closes, (str, bytes, bytearray, memoryview)) or len(closes) != CLOSES:
        raise ValueError(f"Expected {CLOSES} daily closes, with None for a gap")
    if not all(map(_valid_close, closes)):
        raise ValueError("A close must be a positive number or None")
    return closes


def _rising(closes: Closes) -> bool:
    last, before = closes[-1], closes[-1 - RETURN_DAYS]
    return last is not None and before is not None and last / before - 1 > 0


def _size(closes: Closes) -> float:
    """Return the share of a slot to hold, from zero to one."""
    recent = closes[-1 - SWING_DAYS :]
    moves = [
        math.log(b) - math.log(a)
        for a, b in zip(recent, recent[1:], strict=False)
        if a is not None and b is not None
    ]
    swing = pstdev(moves) * math.sqrt(365) if len(moves) >= MIN_SWINGS else 0.0
    return min(1.0, YEARLY_SWING / swing) if swing > 0 else 0.0


def bitcoin_share(closes: Closes, since_sunday: int) -> float:
    """Return 1 to hold Bitcoin or 0 for cash, after any day's close.

    Hold it if it had risen over 28 days at the last Sunday's close, and closed today
    above its 50-day average. ``since_sunday`` is 0 when the last close is a Sunday's.
    """
    if not 0 <= since_sunday <= 6:
        raise ValueError("Count zero to six days since Sunday")
    known = [x for x in _checked(closes) if x is not None]
    if len(known) != CLOSES:
        raise ValueError("Bitcoin needs every close")
    trend = _rising(known[: CLOSES - since_sunday])
    return float(trend and known[-1] > fmean(known[-AVERAGE_DAYS:]))


def targets(bitcoin: Closes, coins: Mapping[str, Closes]) -> dict[str, float]:
    """Return each listed coin's share of the account after a Sunday's close.

    Supply the last 91 UTC daily closes in calendar order. A missing day or
    a day without volume occupies its own slot with None. The caller verifies
    Bitcoin history and list membership before invoking this calculation.

    A share of zero means sell all of it. The caller owns timing, prices, limits
    and orders, and must sell a coin that has left the yearly list.
    """
    if len(coins) > SLOTS or not all(map(ordinary, coins)):
        raise ValueError("Expected at most ten ordinary pairs")
    gate = _rising(_checked(bitcoin))
    shares = {}
    for pair, series in coins.items():
        closes = _checked(series)
        known = sum(x is not None for x in closes) >= MIN_CLOSES
        held = gate and known and _rising(closes)
        shares[pair] = _size(closes) / SLOTS if held else 0.0
    return shares
