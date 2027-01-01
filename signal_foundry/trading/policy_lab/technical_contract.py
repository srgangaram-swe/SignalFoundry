"""One decision at 10:30 Eastern. A quote or an outcome never authorizes a trade."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, StrictInt

from signal_foundry.trading.models import Record, Symbol
from signal_foundry.trading.policy_lab.opening_contract import (
    TECH,
    Error,
    Finite,
    OpeningMethod,
    OpeningOrder,
    Price,
)
from signal_foundry.trading.policy_lab.plan import ENTRY_CAP, HURDLE


class Reading(Record):
    """Signals at 10:30. Scale MACD and ATR by the last close."""

    symbol: Symbol
    close: Price = Field(le=ENTRY_CAP)
    rsi: Error = Field(le=100)
    macd: Finite
    histogram: Finite
    gap: Finite  # close divided by the VWAP estimate minus one, in bp
    atr: Error
    move: Finite
    share: Price = Field(le=1)
    relative: Price | None
    price: Finite  # baseline forecast of the gross basis point return
    augmented: Finite

    @property
    def votes(self) -> tuple[bool, bool, bool]:
        return (50 < self.rsi <= 70, self.macd > 0 and self.histogram > 0, self.gap > 0)

    @property
    def active(self) -> bool:
        return self.relative is not None and self.relative >= 1

    @property
    def passes(self) -> bool:
        return self.active and sum(self.votes) >= 2

    @property
    def blend(self) -> float:
        return (self.price + self.augmented) / 2


class TechnicalFit(Record):
    """Mean absolute deviations from gross, unclipped labels, in basis points."""

    rows: StrictInt = Field(ge=1, le=300)
    price: Error
    augmented: Error
    blend: Error
    zero: Error


class TechnicalDay(Record):
    """Label index matches signal index. A missing endpoint is not a flat return."""

    train: TechnicalFit
    test: TechnicalFit | None
    observed: Error = Field(le=100)
    missing: StrictInt = Field(ge=0, le=5850)
    signals: tuple[Reading, ...] = Field(max_length=15)
    realized: tuple[Finite | None, ...] = Field(max_length=15)
    orders: tuple[OpeningOrder, ...] = Field(min_length=10, max_length=10)


def winner(
    rows: tuple[Reading, ...], key: Literal["price", "augmented", "blend"]
) -> Reading | None:
    """Maximize excess dollars and keep the first tie."""
    best = None
    high = 0.0
    for r in rows:
        score = (getattr(r, key) - HURDLE) * r.close
        if score > high:
            high = score
            best = r
    return best


def selections(rows: tuple[Reading, ...]) -> dict[OpeningMethod, Reading | None]:
    """Pure policy. No arguments for prices or labels from later in the day."""
    base = winner(rows, "price")
    approved = tuple(x for x in rows if x.passes)
    return {
        "hour_hold": next(iter(rows), None),
        "rsi": next((x for x in rows if x.votes[0]), None),
        "macd": next((x for x in rows if x.votes[1]), None),
        "vwap": next((x for x in rows if x.votes[2]), None),
        "rvol": next((x for x in rows if x.active), None),
        "vote": next(iter(approved), None),
        "price": base,
        "augmented": winner(rows, "augmented"),
        "veto": base if base and base.passes else None,
        "combined": winner(approved, "blend"),
    }


def _check_labels(day: TechnicalDay) -> None:
    labeled = [
        (r, y) for r, y in zip(day.signals, day.realized, strict=True) if y is not None
    ]
    fit = day.test
    if len(day.signals) - len(labeled) > day.missing or (fit is None) != (not labeled):
        raise ValueError("Incorrect indicator label coverage")
    if fit is None:
        return
    if fit.rows != len(labeled):
        raise ValueError("Held-out indicator count disagrees")
    for name in ("price", "augmented", "blend", "zero"):
        errors = (abs(y - getattr(row, name, 0.0)) for row, y in labeled)
        actual = math.fsum(errors) / len(labeled)
        if not math.isclose(actual, getattr(fit, name), abs_tol=1e-8, rel_tol=1e-12):
            raise ValueError("Held-out indicator errors disagree")


def audit_technical(days: tuple[TechnicalDay, ...], symbols: tuple[str, ...]) -> None:
    """Reconstruct every selection, including vetoes and the exact return on a fill."""
    for day in days:
        if day.train.rows < 32:
            raise ValueError("Insufficient first-hour training examples")
        by_name = {r.symbol for r in day.signals}
        if tuple(x for x in symbols if x in by_name) != tuple(
            x.symbol for x in day.signals
        ):
            raise ValueError("Indicator list must follow the study order")
        _check_labels(day)
        labels = {r.symbol: y for r, y in zip(day.signals, day.realized, strict=True)}
        selected = selections(day.signals)
        paths: dict[str, tuple[float, float, float] | str] = {}
        for method, order in zip(TECH, day.orders, strict=True):
            if order.outcome == "not_run":
                continue
            picked = selected[method]
            if (picked is None) != (order.outcome == "idle"):
                raise ValueError("Unexpected indicator abstention")
            if picked is None:
                continue
            t = order.trade
            path = (t.buy, t.sell, t.low) if t else order.outcome
            if paths.setdefault(picked.symbol, path) != path:
                raise ValueError("Conflicting paths for the same indicator stock")
            if t is not None:
                label = labels.get(t.symbol)
                if (
                    t.symbol != picked.symbol
                    or label is None
                    or not math.isclose(
                        (t.sell / t.buy - 1) * 10000, label, abs_tol=1e-8, rel_tol=1e-12
                    )
                ):
                    raise ValueError("Purchase and forecast label disagree")
            elif order.outcome == "gap" and not day.missing:
                raise ValueError("Unexpected price gap")
