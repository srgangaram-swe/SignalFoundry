"""One-share, long-only opening study. Each method has its own risk ledger.

Decisions use a five-minute opening range. A triggered order waits one full
minute after the confirming bar closes. Stop signals obey the same delay.
A missed execution invalidates that method for the rest of its five-day
book. No missing fill is converted into a day in cash.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from signal_foundry.trading.policy_lab.opening_contract import (
    COST,
    ENTRY,
    EXIT,
    HISTORY,
    LAST_TRIGGER,
    LATE,
    LOSS,
    METHODS,
    PRICE_LIMIT,
    RANGES,
    TECH,
    OpeningDay,
    OpeningMethod,
    OpeningOrder,
    OpeningTrade,
)
from signal_foundry.trading.policy_lab.opening_model import morning, sample, train
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, MINUTES, Plan


@dataclass(frozen=True)
class Candidate:
    index: int
    high: float
    atr: float
    relative: float


def screen(prior: Array, first: Array) -> list[Candidate]:
    """Opening interest relative to the same five minutes on 14 prior dates.

    Use a preceding fifteenth close for the oldest true range. Require
    observed opening and closing bars and at least 380 observed bars per
    reference day. Daily volume and extrema omit missing bars.
    """
    if len(prior) < 15 or first.shape != (prior.shape[1], 5, 5):
        raise ValueError("Insufficient opening history")
    candidates = []
    for i, bars in enumerate(first):
        if not np.isfinite(bars).all():
            continue
        start, close = bars[0, 0], bars[-1, 3]
        if start < 5 or close <= start or close > ENTRY_CAP:
            continue
        days = prior[-14:, i]
        previous = prior[-15:-1, i, -1, 3]
        if (
            not np.isfinite(previous).all()
            or not np.isfinite(days[:, :5]).all()
            or not np.isfinite(days[:, -1]).all()
            or np.min(np.isfinite(days[:, :, 0]).sum(axis=1)) < 380
        ):
            continue
        if np.nansum(days[:, :, 4], axis=1).mean() < 1_000_000:
            continue
        top = np.maximum(np.nanmax(days[:, :, 1], axis=1), previous)
        bottom = np.minimum(np.nanmin(days[:, :, 2], axis=1), previous)
        atr = float(np.mean(top - bottom))
        if atr <= 0.5:
            continue
        normal = days[:, :5, 4].sum(axis=1).mean()
        ratio = float(bars[:, 4].sum() / normal)
        candidates.append(Candidate(i, float(bars[:, 1].max()), atr, ratio))
    return candidates


def observed_best(opens: Array) -> float:
    """After decisions, check all chronological pairs in O(stocks × minutes).

    Keep one running minimum per symbol. Only observed minute opens at or
    below the order limit can be used. A missing opening price means this
    statistic cannot bound all physically possible trips that day.
    """
    if opens.ndim != 2 or opens.shape[1] != MINUTES or (opens <= 0).any():
        raise ValueError("Invalid opening prices")
    best = Decimal(0)
    for series in opens:
        cheapest = PRICE_LIMIT
        for p in series:
            if not np.isfinite(p) or p > float(PRICE_LIMIT):
                continue
            current = Decimal(str(p))
            best = max(best, current * (1 - COST) - cheapest * (1 + COST))
            cheapest = min(cheapest, current)
    return float(best)


def breakout(day: Array, candidate: Candidate) -> int | None:
    """Return the confirmed entry minute, None for no breakout, -1 for a gap."""
    for t in range(5, LAST_TRIGGER + 1):
        close = day[t, 3]
        if not np.isfinite(close):
            return -1
        if close > candidate.high:
            return t + 2
    return None


def sale(day: Array, entry: int, stop: float | None) -> tuple[int, bool]:
    """Find the first stop signal without using a future fill for the signal."""
    if stop is not None:
        for t in range(entry, EXIT):
            if day[t, 2] <= stop:
                return min(t + 2, EXIT), True
    return EXIT, False


@dataclass
class OneTrip:
    """Settle one trip per day and carry losses within a block."""

    method: OpeningMethod
    pnl: Decimal = Decimal(0)
    failed: bool = False

    def settle(self, trade: OpeningTrade) -> OpeningOrder:
        """Reject an expensive sale or a drawdown before crediting any gain."""
        name = self.method
        pnl = trade.pnl()
        worst = Decimal(str(trade.low)) - Decimal(str(trade.buy)) * (1 + COST)
        if trade.sell > PRICE_LIMIT:
            return OpeningOrder(
                method=name, outcome="exit_limit", trade=trade, net=None
            )
        if min(Decimal(0), self.pnl) + min(pnl, worst) <= -LOSS:
            return OpeningOrder(
                method=name, outcome="loss_limit", trade=trade, net=None
            )
        self.pnl += pnl
        return OpeningOrder(method=name, outcome="closed", trade=trade, net=float(pnl))

    def execute(
        self, symbol: str, series: Array, candidate: Candidate | None
    ) -> OpeningOrder:
        name = self.method
        fixed = LATE if name in TECH else ENTRY
        entry = fixed if candidate is None else breakout(series, candidate)
        if entry is None:
            return OpeningOrder(method=name, outcome="no_break", trade=None, net=0.0)
        if entry < 0 or not np.isfinite(series[entry, 0]):
            return OpeningOrder(method=name, outcome="gap", trade=None, net=None)
        buy = float(series[entry, 0])
        if buy > PRICE_LIMIT:
            return OpeningOrder(
                method=name, outcome="entry_limit", trade=None, net=None
            )
        stop = buy - 0.1 * candidate.atr if candidate else None
        exit_at, stopped = sale(series, entry, stop)
        path = series[entry:exit_at]
        sell = float(series[exit_at, 0])
        if not np.isfinite(path).all() or not np.isfinite(sell):
            return OpeningOrder(method=name, outcome="gap", trade=None, net=None)
        return self.settle(
            OpeningTrade(
                symbol=symbol,
                entry=entry,
                exit=exit_at,
                buy=buy,
                sell=sell,
                low=min(float(path[:, 2].min()), sell),
                relative=candidate.relative if candidate else None,
                stop=stop,
                stopped=stopped,
            )
        )

    def decide(
        self,
        symbols: tuple[str, ...],
        market: Array,
        index: int | None,
        candidate: Candidate | None,
    ) -> OpeningOrder:
        if self.failed:
            return OpeningOrder(
                method=self.method, outcome="not_run", trade=None, net=None
            )
        if index is None:
            return OpeningOrder(method=self.method, outcome="idle", trade=None, net=0.0)
        result = self.execute(symbols[index], market[index], candidate)
        self.failed = result.net is None
        return result


def evaluate_openings(plan: Plan, bars: Array) -> tuple[OpeningDay, ...]:
    """Rolling single-trip comparisons. The model sees no future session.

    Keep only the last 20 prior sessions per fit. Scan price paths once per
    strategy, and compute the retrospective bound after dispatching all choices.
    """
    if (
        bars.shape != (len(plan.days), len(plan.symbols), MINUTES, 5)
        or len(bars) - plan.test_days != HISTORY
    ):
        raise ValueError("Incorrect opening study dimensions")
    accounts = [OneTrip(k) for k in METHODS]
    output = []
    for i in range(HISTORY, len(bars)):
        prior = bars[i - HISTORY : i]
        day = bars[i]
        model, train_error = train(prior)
        start = day[:, :5]
        current = morning(start)
        screened = screen(prior, start)
        first = next(iter(screened), None)
        popular = max(
            (v for v in screened if v.relative >= 1),
            key=lambda v: v.relative,
            default=None,
        )
        orders = []
        for account in accounts:
            method = account.method
            if method in RANGES:
                pick = popular if method == "volume" else first
                index = pick.index if pick else None
            else:
                pick = None
                index = (
                    0
                    if method == "early_hold"
                    else model.choice(current, stratified=method == "graph")
                )
            orders.append(account.decide(plan.symbols, day, index, pick))
        output.append(
            OpeningDay(
                train=train_error,
                test=model.errors(sample(current, day)),
                observed=observed_best(day[:, :, 0]),
                missing=int(np.isnan(day[:, :, 0]).sum()),
                orders=tuple(orders),
            )
        )
    return tuple(output)
