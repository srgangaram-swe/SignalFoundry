"""Decimal repricing independent of model rewards. No broker operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from signal_foundry.trading.models import Limits
from signal_foundry.trading.policy_lab.contracts import Fill, Mode, Totals, Trial
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import ARRIVALS, FEE, HOLD, SLOTS

ZERO = Decimal(0)
CHARGE = Decimal(FEE) / 10000
LIMITS = Limits()


@dataclass
class Book:
    method: Mode
    daily: list[Decimal]
    tickets: list[Fill] = field(default_factory=list)
    fees: Decimal = ZERO
    exposure: int = 0
    incomplete: bool = False

    def place(self, slot: int, symbol: str, day: Array, delay: int) -> None:
        """Only the first missed or unsafe execution can change the book."""
        if self.incomplete:
            self.tickets.append(
                Fill(
                    slot=slot,
                    symbol=symbol,
                    delay=delay,
                    buy=None,
                    sell=None,
                    low=None,
                    net=None,
                    problem="not_run",
                )
            )
            return
        d, i = divmod(slot, SLOTS)
        start = ARRIVALS[i]
        end = start + (350 if self.method == "passive" else HOLD)
        parent = day[start : end + 1]
        buy = parent[delay, 0]
        form = Fill(
            slot=slot,
            symbol=symbol,
            delay=delay,
            buy=None,
            sell=None,
            low=None,
            net=None,
            problem=None,
        )
        if not np.isfinite(buy):
            result = form.model_copy(update={"problem": "missing_entry"})
        elif buy > float(LIMITS.maximum_order_notional):
            result = form.model_copy(
                update={"buy": float(buy), "problem": "entry_limit"}
            )
        elif not np.isfinite(parent).all() or (
            delay > 0
            and self.method not in {"midpoint"}
            and not np.isfinite(day[start - 1]).all()
        ):
            result = form.model_copy(update={"buy": float(buy), "problem": "gap"})
        else:
            result = self._fill(form, d, parent[delay:])
        self.incomplete = result.problem is not None
        self.tickets.append(result)

    def _fill(self, form: Fill, d: int, prices: Array) -> Fill:
        buy = Decimal(str(prices[0, 0]))
        sell = Decimal(str(prices[-1, 0]))
        low = min(sell, Decimal(str(prices[:-1, 2].min())))
        order = form.model_copy(
            update={"buy": float(buy), "low": float(low), "sell": float(sell)}
        )
        if sell > LIMITS.maximum_order_notional:
            return order.model_copy(update={"problem": "exit_limit"})
        cost = (buy + sell) * CHARGE
        net = sell - buy - cost
        anchor = min(ZERO, sum(self.daily[:d], ZERO)) + self.daily[d]
        if anchor + min(net, low - buy * (1 + CHARGE)) <= -LIMITS.maximum_session_loss:
            return order.model_copy(update={"problem": "loss_limit"})
        self.fees += cost
        self.daily[d] += net
        self.exposure += len(prices) - 1
        return order.model_copy(update={"net": float(net)})

    def report(self) -> Trial:
        summary = None
        if not self.incomplete:
            net = peak = dd = ZERO
            for value in self.daily:
                net += value
                peak = max(peak, net)
                dd = min(dd, net - peak)
            summary = Totals(
                gross=float(net + self.fees),
                costs=float(self.fees),
                net=float(net),
                drawdown=float(dd),
                daily=tuple(map(float, self.daily)),
                exposed=self.exposure,
            )
        return Trial(method=self.method, orders=tuple(self.tickets), totals=summary)
