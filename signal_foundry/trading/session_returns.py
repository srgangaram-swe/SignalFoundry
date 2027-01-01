"""Net daily results for long-only, flat-at-close historical experiments.

The daily denominator includes unused cash and prior gains or losses. The
position limit defines a reference bankroll, never a broker balance. Report
the complete calendar even when a rule stays in cash for the whole period.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import Field, FiniteFloat

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import Limits, Record
from signal_foundry.trading.rehearsal import BUFFER, LAG, RoundTrip

ZERO = Decimal(0)
TARGET_PCT = 5


class DateMark(Record):
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    first: int = Field(ge=0, lt=20000)
    last: int = Field(ge=0, lt=20000)
    passive: FiniteFloat
    upper_usd: FiniteFloat = Field(ge=0)


class SessionReturn(Record):
    opening_equity: FiniteFloat = Field(gt=0)
    trades: int = Field(ge=0, le=500)
    gross: FiniteFloat
    costs: FiniteFloat = Field(ge=0)
    net: FiniteFloat
    pct: FiniteFloat
    reached: bool = Field(strict=True)
    possible: bool = Field(strict=True)
    exposed_minutes: int = Field(ge=0, le=1440)


def dates(
    days: tuple[Session, ...],
    times: dict[datetime, int],
    prices: tuple[Decimal, ...],
    limits: Limits,
    fee: Decimal,
    window: int,
) -> tuple[DateMark, ...]:
    """Upper bound on long-only profit at the observed minute opens.

    Perfect foresight takes every positive one-minute price change and
    sidesteps every decline. Ignoring frictions, caps and lag only raises
    the bound. It never enters a signal, model selection or order path.
    """
    frames = []
    for s in days:
        first, last = times[s.opening], times[s.closing - MINUTE]
        a = prices[times[s.opening + (window + LAG) * MINUTE]]
        b = prices[times[s.closing - BUFFER * MINUTE]]
        gain = sum(
            (max(ZERO, prices[i] - prices[i - 1]) for i in range(first + 1, last + 1)),
            ZERO,
        )
        frames.append(
            DateMark(
                day=s.day,
                first=first,
                last=last,
                passive=float(b - a - (a + b) * fee),
                upper_usd=float(gain * limits.quantity),
            )
        )
    return tuple(frames)


def daily(
    frames: tuple[DateMark, ...],
    trades: tuple[RoundTrip, ...],
    times: dict[datetime, int],
    prices: tuple[Decimal, ...],
    limits: Limits,
    fee: Decimal,
    marks: list[float],
) -> tuple[SessionReturn, ...]:
    """One chronological pass. Reconcile each close against the marked path."""
    equity = initial = limits.maximum_position_notional
    index = 0
    rows = []
    for frame in frames:
        gross = cost = ZERO
        exposed = 0
        start = index
        while index < len(trades) and times[trades[index].entry] <= frame.last:
            trade = trades[index]
            a, b = times[trade.entry], times[trade.exit]
            if not frame.first <= a < b <= frame.last:
                raise FoundryError(
                    "backtest_overnight", "The position crossed a session."
                )
            gross += limits.quantity * (prices[b] - prices[a])
            cost += limits.quantity * (prices[b] + prices[a]) * fee
            exposed += b - a
            index += 1
        net = gross - cost
        target = equity * TARGET_PCT / 100
        if (
            equity <= 0
            or equity + net <= 0
            or marks[frame.last] != float(equity + net - initial)
            or float(gross) > frame.upper_usd
        ):
            raise FoundryError("backtest_balance", "Cannot reconcile daily equity.")
        rows.append(
            SessionReturn(
                opening_equity=float(equity),
                trades=index - start,
                gross=float(gross),
                costs=float(cost),
                net=float(net),
                pct=float(100 * net / equity),
                reached=net >= target,
                possible=frame.upper_usd >= float(target),
                exposed_minutes=exposed,
            )
        )
        equity += net
    if index != len(trades):
        raise FoundryError(
            "backtest_coverage", "Trade outside the evaluation calendar."
        )
    return tuple(rows)
