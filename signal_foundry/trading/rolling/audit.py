"""Recompute the worker's observed labels and cash ledger on the receiving side."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from signal_foundry.trading.backtest import MarkedPath
from signal_foundry.trading.market_time import EASTERN, MINUTE
from signal_foundry.trading.models import Limits
from signal_foundry.trading.rehearsal import BUFFER, LAG

if TYPE_CHECKING:
    from signal_foundry.trading.rolling.contracts import RollingReport


def _check(amount: float, reference: float) -> None:
    if not math.isclose(amount, reference, abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError("A forecast label or trading balance does not reconcile")


def _ledger(report: RollingReport, path: MarkedPath, horizon: int) -> None:
    """Independently reprice every minute including the entry, exit and flat spans."""
    limits = Limits()
    cap = float(limits.maximum_order_notional)
    fee = report.fee_bps / 10000
    if len(path.deals) * 2 > limits.max_orders:
        raise ValueError("Order budget exceeded")
    net = fees = 0.0
    cursor = 0
    prices = report.prices
    marks = [0.0] * len(prices)
    trade = 0
    for day, result in zip(report.dates, path.daily, strict=True):
        opening = report.starting_equity + net
        _check(result.opening_equity, opening)
        exposure = 0
        initial, spent, first = net, fees, trade
        while trade < len(path.deals) and path.deals[trade].opened <= day.last:
            item = path.deals[trade]
            a, b = item.opened, item.closed
            if (
                not max(day.first + 20 + LAG, cursor) <= a < b <= day.last + 1 - BUFFER
                or (a - day.first - 20 - LAG) % 5
                or (b - a) % 5
                or (horizon == 30 and (b - a > 30 or a + 30 > day.last + 1 - BUFFER))
            ):
                raise ValueError("Trade outside the allowed holding grid")
            buy, sell = prices[a], prices[b]
            if max(buy, sell) > cap:
                raise ValueError("Order size exceeded")
            for j in range(cursor, a):
                marks[j] = net
            for j in range(a, b):
                marks[j] = net + prices[j] - buy * (1 + fee)
            cost = (sell + buy) * fee
            gross = sell - buy
            _check(item.gross, gross)
            _check(item.fee, cost)
            _check(item.net, gross - cost)
            fees += cost
            net += gross - cost
            _check(item.cumulative, net)
            marks[b] = net
            cursor = b + 1
            trade += 1
            exposure += b - a
        for j in range(cursor, day.last + 1):
            marks[j] = net
        cursor = day.last + 1
        _check(result.net, net - initial)
        _check(result.costs, fees - spent)
        _check(result.gross, result.net + result.costs)
        _check(result.pct, 100 * result.net / opening)
        if (
            exposure != result.exposed_minutes
            or trade - first != result.trades
            or result.reached != (result.pct >= 5)
        ):
            raise ValueError("Incorrect daily summary")
    if trade != len(path.deals):
        raise ValueError("Unexpected trade")
    peak = worst = 0.0
    for observed, expected in zip(path.values, marks, strict=True):
        _check(observed, expected)
        peak = max(peak, expected)
        worst = min(worst, expected - peak)
    _check(path.drawdown, worst)
    _check(path.costs, fees)


def reconcile(report: RollingReport) -> None:
    """Validate a bounded exchange clock before dereferencing any trade index."""
    cursor = 0
    for day in report.dates:
        if not (
            cursor == day.first < day.last < len(report.times)
            and day.last - cursor < 390
        ):
            raise ValueError("Invalid session length")
        first = report.times[day.first]
        if first.astimezone(EASTERN).date().isoformat() != day.day or any(
            report.times[i] != first + (i - day.first) * MINUTE
            for i in range(day.first, day.last + 1)
        ):
            raise ValueError("Unexpected minute gap")
        cursor = day.last + 1
    _check(report.starting_equity, float(Limits().maximum_position_notional))
    for period, grid in ((5, report.points), (30, report.longer.points)):
        for p in grid:
            a = p.opened
            if a + period >= len(report.prices):
                raise ValueError("Invalid forecast index")
            _check(
                p.actual_bps, 10000 * (report.prices[a + period] / report.prices[a] - 1)
            )
    for fit in report.experiments:
        _ledger(report, fit.path, 5)
    for row in report.longer.policies:
        _ledger(report, row.path, 30)
