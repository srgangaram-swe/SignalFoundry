"""Replay the same candidate lists with and without immediate sale proceeds."""

from __future__ import annotations

import numpy as np

from signal_foundry.trading.pace.ledger import (
    Cash,
    SessionBook,
    Signal,
    Ticket,
    debit,
    price_trip,
)
from signal_foundry.trading.pace.schedule import MAX_TRIPS
from signal_foundry.trading.policy_lab.opening_contract import PRICE_LIMIT
from signal_foundry.trading.policy_lab.panel import Array


def _fill(signal: Signal, series: Array, cash: Cash) -> Ticket | None:
    """Check the simulated debit before consulting any later price."""
    entry = signal.minute + 1
    start = series[entry, 0]
    buy = float(start) if np.isfinite(start) else None
    sell = low = None
    if buy is not None and buy <= PRICE_LIMIT:
        if debit(buy) > cash.available:
            return None
        lows = series[entry : signal.sale, 2]
        end = series[signal.sale, 0]
        if np.isfinite(lows).all() and np.isfinite(end):
            sell = float(end)
            low = min(float(lows.min()), sell)
    status, net = price_trip(cash.loss_base, buy, sell, low)
    return Ticket(
        signal=signal,
        buy=buy,
        sell=sell,
        low=low,
        status=status,
        net=None if net is None else float(net),
    )


def session(
    cash: Cash, candidates: list[Signal], symbols: tuple[str, ...], day: Array
) -> SessionBook:
    """Settle the prior day. Skip while invested. Preserve a failed fill and stop."""
    cash.start()
    start = cash.prior
    orders = []
    rejected = 0
    for signal in candidates:
        if cash.failed or cash.trips >= MAX_TRIPS:
            break
        if signal.minute <= cash.sold:
            continue
        trade = _fill(signal, day[symbols.index(signal.symbol)], cash)
        if trade is None:
            rejected += 1
            continue
        orders.append(trade)
        cash.post(trade)
    return SessionBook(
        orders=tuple(orders),
        rejected=rejected,
        net=None if cash.failed else float(cash.prior - start),
    )
